import comet_ml
import numpy as np
import torch 
import argparse
import json
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

from sparsecoding import inference
from sparsecoding import models

import utils as ut
from data import load_datasets

torch.set_default_dtype(torch.float32)

writer = comet_ml.Experiment(
    project_name="BCT-SC",
)


def parse_arguments()->dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--config_file", type=str, default="all_datasets",)
    known_args, _ = parser.parse_known_args()
    
    # Load config
    with open(f"config/{known_args.config_file}.json") as json_file:
        config = json.load(json_file)
    
    # load cmd line arguments
    for name,val in config.items():
        parser.add_argument(
            f"--{name}",
            default=val,
            help="name",
            type=type(val)
        )
    opt = parser.parse_args()
    config = vars(opt)
    return config


def train_model():
    """train model"""
    pid = os.getpid()

    # parse arguments and config file
    config = parse_arguments()
    config["exp_folder"] = f"exp/{writer.get_name()}_{pid}_H={config['n_basis']}_dB={config['db']}_seed={config['seed']}" 
    if not os.path.isdir(config["exp_folder"]):
        os.makedirs(config["exp_folder"])
    with open(os.path.join(config["exp_folder"], f"config_{pid}.json"),"w") as outfile:
        json.dump(config, outfile, indent=4)
    
    writer.log_parameters(
        config,
    )

    device = torch.device(config["device"])

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])


    # load the datasets
    if config["datasets"] == "all":
        print("Loading all datasets...")
        lms = load_datasets(config["datasets"])
        sphering_transform = ut.load_all_datasets_sphering_transform()
    else:
        print("Loading subset of datasets...")
        if isinstance(config["datasets"],str):
            dataset_path = [ config["datasets"] ]
        else:
            dataset_path = config["datasets"]
        lms = load_datasets(dataset_path)
        val,vec = ut.compute_eig(lms)
        signed_vec = np.copy(vec)
        signed_vec[:,0] =  signed_vec[:,0]/np.sign(signed_vec[0,0])
        signed_vec[:,1] = -signed_vec[:,1]/np.sign(signed_vec[0,1])
        signed_vec[:,2] =  signed_vec[:,2]/np.sign(signed_vec[0,2])

        sphering_transform = (
                    np.diag(1. / np.sqrt(val))
                    @ signed_vec.T
        )
        sphering_transform = sphering_transform[(0,2,1),:]
        print("Sphering transform computed:")
        print(sphering_transform)

    whitened_lms = torch.from_numpy(lms@sphering_transform.T)
    torch.testing.assert_close(torch.cov(whitened_lms.T).float(), torch.eye(3)) 
    print("done")

    whitened_lms = whitened_lms.float().to(device)

    desired_mse = 1/10**(config["db"]/10)

    # batch the data
    batch_idxs = ut.get_batch_indeces(
        data = whitened_lms,
        n_batches=config["n_updates"],
        batch_size=config["batch_size"],
    )

    lca = inference.LCA(
        coeff_lr      = config["coeff_lr"],
        threshold     = config["initial_threshold"],
        n_iter        = config["n_iter"],
        nonnegative = True
    )
    sc = models.SparseCoding(
        inference_method = lca,
        n_basis          = config["n_basis"],
        n_features       = whitened_lms.shape[1],
        dictionary_lr    = 7*config["dict_lr"],
        device           = device
    )

    dbs = []
    beta = 0.98
    for ii in tqdm(range(config["n_updates"])):
        
        batch = whitened_lms[batch_idxs[ii,:],:]

        # infer coefficients
        a = sc.inference_method.infer(batch, sc.dictionary)

        # update dictionary
        sc.update_dictionary(batch, a)
        
        if ii == 2000:
            sc.dictionary_lr /= 7

        # normalize dictionary
        sc.normalize_dictionary()

        # compute current loss
        loss = sc.compute_loss(batch, a)

        # compute MSE
        # mse = torch.mean(torch.norm(batch-a@sc.dictionary.T,dim=1)**2).item()
        mse = ((batch-a@sc.dictionary.T)**2).mean().item()

        # update threshold
        sc.inference_method.threshold += config["thresh_lr"]*(desired_mse-mse)

        dbs.append(10*np.log10(1/mse))
        if ii % 100 == 0:
            fig,ax = plt.subplots(subplot_kw={'projection': 'polar'})
            for j in range(config["n_basis"]):
                
                # project onto plane orthogonal of luminance
                normal = np.asarray([1,0,0])

                v = sc.dictionary[:,j].cpu().numpy()
                projection = v - np.dot(v, normal) / np.dot(normal, normal) * normal

                mag,angle = *ut.cart2pol(projection[1],projection[2]),

                ax.quiver(
                    0,
                    0,
                    angle,
                    mag,
                    color="k",
                    angles="xy", 
                    scale_units='xy', 
                    scale=1.,
                    width=0.015,
                    zorder=5
                )

            ax.set_ylim([0,1])
            ax.set_title(f"db: {10*np.log10(1/mse):.2f} $\lambda$: {sc.inference_method.threshold:.2f}")  
            
            asset_path = f"{config['exp_folder']}/projected_basis_update={ii}.png"
            plt.savefig(
                asset_path
            )
            plt.close()
            writer.log_image(
                image_data=asset_path,
                name="projected_basis",
                step=ii
            )
        if ii%10 == 0:
            file = f"{config['exp_folder']}/learned_dictionary_{ii}.pt"
            sc.save_dictionary(file)
    

    # save learned parameters
    file = f"{config['exp_folder']}/learned_dictionary.pt"
    sc.save_dictionary(file)
    torch.save(
        sc.inference_method.threshold,
        file+"_threshold.pt"
    )

    fig,ax = plt.subplots()
    ax.plot(dbs)
    ax.axhline(config["db"],c="grey")
    asset_path = f"{config['exp_folder']}/db_over_updates.png"
    plt.savefig(
        asset_path
    )
    plt.close()
    writer.log_image(
        image_data=asset_path,
        name="db_over_updates",
        step=ii
    )

            
if __name__ == '__main__':
    train_model()
    writer.end()
