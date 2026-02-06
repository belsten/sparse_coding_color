import numpy as np
import h5py
from utils import get_cone_sensitivities, psychometric_response
from pathlib import Path
import os
import torch
import glob
import pandas as pd
import scipy.io as sio
from typing import Union, Tuple

BASE_DIR = Path(__file__).resolve().parent


def convert_ntire_image_to_lms(path_to_dataset:str):
    """Convert NTIRE images to LMS"""
    _,cone_sensitivity = get_cone_sensitivities()

    flist = open(BASE_DIR / "data_fnames" / "ntire.csv", "r").read()
    flist = flist.split(',\n')
    lms_list = []
    
    for fname in flist:
        with h5py.File(os.path.join(path_to_dataset, fname), 'r') as f:
            himg = np.asarray(f["cube"])
            C,H,W = himg.shape
            lms = (cone_sensitivity.T@himg.reshape([C,H*W])).T.reshape([H,W,3])
            lms = lms/lms.mean(axis=(0,1),keepdims=True)
            lms = psychometric_response(lms,1)
            lms_list.append(lms)

    lms_list = np.asarray(lms_list)
    torch.save(lms_list, BASE_DIR / "datasets" / "natural_ntire.pt", pickle_protocol=4)


def convert_ruderman_image_to_lms(path_to_dataset:str):
    """Convert Ruderman images to LMS"""
    _,cone_sensitivity = get_cone_sensitivities()

    flist = glob.glob(os.path.join(path_to_dataset, "*.refl"))

    photo_names = [i.split(".")[-3].split('/')[-1] for i in flist]
    photo_names = list(set(photo_names))

    def read_image_from_refl(fname):
        with open(fname, "rb") as f:
            return np.fromfile(f,dtype=np.float32).reshape([128,128])

    image_data = []
    wavelengths = []

    for name in photo_names:
        data = []
        wavelength = []
        for file in flist:
            if name in file:
                data.append(read_image_from_refl(file))
                wavelength.append(int(file.split(".")[-2]))
        data = np.asarray(data)
        wavelength = np.asarray(wavelength)
        order = wavelength.argsort()
        wavelengths.append(wavelength[order])
        image_data.append(data[order,:,:])

    himgs = np.asarray(image_data) # shape: (N, 43, 128, 128)

    def get_sensitivies(wavelengths):        
        spectral_sensitivies = pd.read_csv(BASE_DIR / 'color_conversion' / 'linss10e_1.csv',sep=",",header=None)
        lmbda = np.asarray(list(spectral_sensitivies.iloc[:,0]))

        mask = []
        for i,w in enumerate(wavelengths):
            mask.append(np.where(lmbda == w)[0])
        mask = np.asarray(mask)
        l = np.asarray(list(spectral_sensitivies.iloc[:,1]))[mask]
        m = np.asarray(list(spectral_sensitivies.iloc[:,2]))[mask]
        s = np.asarray(list(spectral_sensitivies.iloc[:,3]))[mask]
        return np.asarray([l,m,s]).squeeze().T

    cone_sensitivity = get_sensitivies(wavelengths[0]) 

    lms_list = []  
    
    for i in range(himgs.shape[0]):
        himg = himgs[i,:,:,:]
        C,H,W = himg.shape
        lms = (cone_sensitivity.T@himg.reshape([C,H*W])).T.reshape([H,W,3])
        lms = lms/lms.mean(axis=(0,1),keepdims=True)
        lms = psychometric_response(lms,1)
        lms_list.append(lms)
    lms_list = np.asarray(lms_list)
    torch.save(lms_list, BASE_DIR / "datasets" / "ruderman.pt")


def convert_50hyperspectral_to_lms(path_to_dataset:str):
    """Convert 50hyperspectral (foster & reeves) to LMS"""
    _,cone_sensitivity = get_cone_sensitivities()

    flist = open(BASE_DIR / "data_fnames" / "50hyperspectral.csv", "r").read()
    flist = flist.split(',\n')
    lms_list = []

    for fname in flist:

        data_dict = sio.loadmat(os.path.join(path_to_dataset, fname))
        image = np.asarray(data_dict['hsi'])[:248,:328,:31] # sizes vary by a pixel or two, this is the smallest
        lms = image@cone_sensitivity
        lms = lms/lms.mean(axis=(0,1),keepdims=True)
        lms = psychometric_response(lms,1)
        lms_list.append(lms)
    lms_list = np.asarray(lms_list)
    torch.save(lms_list, BASE_DIR / "datasets" / "50hyperspectral.pt")


def convert_barcelona_to_lms(path_to_dataset:str):
    """Convert Barcelona images to LMS"""
    img_files = []
    for i in range(1,5):
        img_files += glob.glob(os.path.join(path_to_dataset, "natural0%i_SS_LMS/SS_LMS_Munsell/*.mat"%(i)))


    lms_list = []
    for i,filename in enumerate(img_files):
        data_dict = sio.loadmat(filename)
        image = np.asarray(data_dict['foveon_processed'])
        image = image[:,200:,:]
        image = image/image.mean(axis=(0,1),keepdims=True)
        image = psychometric_response(image,1)
        lms_list.append(image)
        
    lms_list = np.asarray(lms_list)
    torch.save(lms_list, BASE_DIR / "datasets" / "barcelona.pt", pickle_protocol=4)


def convert_kyoto_to_lms(path_to_dataset:str):
    """Convert Kyoto images to LMS"""
    img_files = glob.glob(os.path.join(path_to_dataset, "*.mat"))

    lms_list = []

    for i,filename in enumerate(img_files):
        data_dict = sio.loadmat(filename)
        img_dim = np.asarray(data_dict['OL']).shape
        
        img = np.zeros([500,500,3])
        img[:,:,0] = np.asarray(data_dict['OL'])[:500,:500]
        img[:,:,1] = np.asarray(data_dict['OM'])[:500,:500]
        img[:,:,2] = np.asarray(data_dict['OS'])[:500,:500]
        
        lms_list.append(img)
    lms_list = np.asarray(lms_list)
    torch.save(lms_list, BASE_DIR / "datasets" / "kyoto.pt")


def load_datasets(paths:Union[str, list]="all") -> np.ndarray:
    if paths == "all":
        paths = [
            BASE_DIR / "datasets" / "ruderman.pt",
            BASE_DIR / "datasets" / "kyoto.pt",
            BASE_DIR / "datasets" / "barcelona.pt",
            BASE_DIR / "datasets" / "50hyperspectral.pt",
            BASE_DIR / "datasets" / "natural_ntire.pt",
        ]
    
    all_lms = np.zeros([0,3])
    for _,path in enumerate(paths):

        lms = torch.load(path,weights_only=False)
        lms = lms - lms.mean(axis=(1,2,3),keepdims=True)
    
        lms = (lms.reshape([-1,3]))
        all_lms = np.concatenate([all_lms,lms],axis=0)

    return all_lms


def load_all_datasets_sphering_transform(path:str=None):
    if path is None:
        path = BASE_DIR / "sphering_transforms" / "all_datasets.pt"

    if os.path.exists(path):
        return torch.load(path,weights_only=False)["sphering_transform"]
    else:
        print("Sphering transform not found.")
        return None