import numpy as np
import torch 
import pickle 
import warnings
import h5py
import glob
import os
import json
from typing import Union, Tuple
import matplotlib.pyplot as plt

from sparsecoding import inference
from sparsecoding import models

import torchvision

from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyArrowPatch, ArrowStyle
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.proj3d import proj_transform

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def cart2pol(x, y):
    """Returns (rho, phi)"""
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return (rho, phi)


def pol2cart(rho, phi):
    """Returns (x, y)"""
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    return (x, y)


def compute_eig(pixels):
    C = np.cov(pixels.T)
    val,vec = np.linalg.eig(C)

    # sort eigvecs,vals based on vals
    idx = val.argsort()[::-1]
    val = val[idx]
    vec = vec[:,idx]
    return val,vec


def convert_mse_to_dB(mse):
    return 10*torch.log10(1/mse)


def convert_dB_to_mse(db):
    return 1/(10**(db/10))


def get_batch_indeces(data:torch.Tensor, n_batches:int, batch_size:int) -> torch.Tensor:
    if data.shape[0] > batch_size*n_batches:
        # data is larger than the desired samples
        batch_idxs = torch.randperm(data.shape[0])[:batch_size*n_batches]
        batch_idxs = batch_idxs.reshape([n_batches,batch_size])
    else:
        # data is smaller than the desired samples
        batch_idxs = torch.zeros([0,batch_size])
        n_updates_in_dataset = data.shape[0]//batch_size

        while batch_idxs.shape[0] < n_batches:
            shuffled_dataset_idxs = torch.randperm(data.shape[0])[:n_updates_in_dataset*batch_size]
            batch_idxs = torch.concat(
                [batch_idxs, shuffled_dataset_idxs.reshape([n_updates_in_dataset,batch_size])],
                dim=0
            )
        batch_idxs = batch_idxs[:n_batches,:]
    return batch_idxs.int()


# def load_NTIRE_image_as_lms(image_file):
#     _,cone_sensitivities = get_cone_sensitivities()
#     with h5py.File(image_file, 'r') as f:
#         himg = np.asarray(f["cube"])
#         C,H,W = himg.shape
#         lms = cone_sensitivities.T@himg.reshape([C,H*W])
#         lms = lms.T.reshape([H,W,3])
#         lms = lms/lms.mean(axis=(0,1),keepdims=True)
#         lms = psychometric_response(lms,1)
#     return lms


def get_cone_sensitivities(path=None, downsample=True) -> Tuple[np.ndarray, np.ndarray]:
    if path is None:
        path = BASE_DIR / "color_conversion" / "sensitivity_LMS_Stockman_Sharpe_10deg_2000.cpkl"
    with open(path, 'rb') as f:
        cone_sensitivity = pickle.load(f)
        if downsample:
            cone_sensitivity = cone_sensitivity[::10]
    cone_sensitivity /= np.max(cone_sensitivity, 0)
    wavelength = np.linspace(400,700,cone_sensitivity.shape[0])
    return wavelength,cone_sensitivity


def psychometric_response(x:np.ndarray, k:Union[float,np.ndarray]) -> np.ndarray:
    return 1-np.exp(-k*x)


def LMS_to_RGB(lms:np.ndarray,lms_mean:np.ndarray) -> np.ndarray:
    # lms = (lms/2+lms_mean)
    lms = lms+lms_mean
    if lms.min() < 0:
        warnings.warn("Warning: LMS value(s) less than 0 encountered. Clipping data.")
    if lms.max() > 1:
        warnings.warn("Warning: LMS value(s) greater than 1 encountered. Clipping data.")
    rgb = lms@get_LMS_to_RGB().T  
    rgb = rgb.clip(min=0,max=1)
    return rgb


def LMS_to_sRGB_via_linear_LMS(lms:np.ndarray, lms_mean:np.ndarray, white_balance_scale:float=None) -> np.ndarray:
    # lms = (lms/2+lms_mean)
    lms = lms+lms_mean
    if lms.min() < 0:
        warnings.warn("Warning: LMS value(s) less than 0 encountered. Clipping data.")
    if lms.max() > 1:
        warnings.warn("Warning: LMS value(s) greater than 1 encountered. Clipping data.")
    lms = lms.clip(min=0,max=1-1e-10)
    linear_lms = -np.log(1-lms)
    rgb = linear_lms@get_LMS_to_RGB().T  
    if white_balance_scale is not None:
        rgb = white_balance_scale*rgb/rgb.mean(axis=(0,1),keepdims=True)
    return linRGB_to_sRGB(rgb)


def linRGB_to_sRGB(linRGB, *, do_clip=True):
    sRGB = 12.92 * linRGB
    mask = linRGB > 0.0031308
    sRGB[mask] = (1.055 * (linRGB[mask] ** (1/2.4))) - 0.055
    if do_clip:
        sRGB = np.clip(sRGB, 0, 1)
    return sRGB


def get_LMS_to_XYZ() -> np.ndarray:
    lmstoXYZ = np.asarray([
        [1.9102,-1.1121,0.2019],
        [0.3710, 0.6291,0.0,],
        [0.0,    0.0,   1.0]
    ])
    return lmstoXYZ


def get_XYZ_to_RGB() -> np.ndarray:
    XYZtoRGB = np.linalg.inv(np.asarray([
        [0.4124,0.3576,0.1805],
        [0.2126,0.7152,0.0722],
        [0.0193,0.1192,0.9505]
    ]))
    return XYZtoRGB


def get_LMS_to_XYZD65() -> np.ndarray:
    lmstoXYZD65 = np.linalg.inv(np.asarray([
        [ 0.4002,0.7076,-0.0808],
        [-0.2263,1.1653, 0.0457],
        [ 0.0,   0.0,    0.9182]
    ]))
    return lmstoXYZD65


def get_XYZD65_to_LMS() -> np.ndarray:
    XYZD65tolms = np.asarray([
        [ 0.4002,0.7076,-0.0808],
        [-0.2263,1.1653, 0.0457],
        [ 0.0,   0.0,    0.9182]
    ])
    return XYZD65tolms


def get_LMS_to_RGB() -> np.ndarray:
    return get_XYZ_to_RGB()@get_LMS_to_XYZD65()


def get_sc_responses_to_munsell(sc, sphering_matrix,colors="mean",feedforward=False):
    d = torch.load('../data/munsell_psy.pt',weights_only=False)
    

    lms = d['lms'][1:-1,1:,:]
    rgb = d['rgb'][1:-1,1:,:]

    achrome_lms = d['lms'][:,0,:]
    achrome_rgb = d['rgb'][:,0,:]

    sphered_chrom = lms@sphering_matrix.T
    if not feedforward:
        sc_chrom = sc.inference_method.infer(
            torch.from_numpy(sphered_chrom.reshape([-1,3])).float(), 
            sc.dictionary
        )
    else:
        sc_chrom = torch.from_numpy(sphered_chrom.reshape([-1,3])).float()@sc.dictionary
        sc_chrom = sc_chrom.clip(min=0.0)

    sc_chrom = sc_chrom.reshape([lms.shape[0],lms.shape[1],sc.n_basis])

    sphered_achrom = achrome_lms@sphering_matrix.T
    sc_achrom = sc.inference_method.infer(torch.from_numpy(sphered_achrom.reshape([-1,3])).float(), sc.dictionary)

    X,Y = np.meshgrid(
        np.linspace(-0.5,lms.shape[1]+0.5,lms.shape[1]),
        np.linspace(-0.5,lms.shape[0]+0.5,lms.shape[0])
    )

    # Find the achromatic vectors 
    abs_z_value = sc.dictionary[0,:].abs().numpy()
    achromatic_vectors = np.flip(abs_z_value.argsort())[:2]

    sc_colors = []
    for i in range(sc.n_basis):

        if i in achromatic_vectors:
            maxx = sc_achrom[:,i].argmax()
            max_rgb = achrome_rgb[maxx,:].reshape([1,3])
            sc_colors.append(max_rgb.squeeze())
            continue

        image = sc_chrom[:,:,i].numpy()
        if colors == "mean":
            A = image.sum()

            x = np.exp(np.linspace(-np.pi,np.pi,X.shape[1])*1j)
            Xphase = (x.reshape([X.shape[1],1]).repeat(X.shape[0],axis=1)).T

            x_cms_phase = (Xphase * image).sum() / A
            x_cms_angle = np.angle(x_cms_phase)
            x_cms_circ = (x_cms_angle+np.pi)/(2*np.pi)*X.shape[1]
            y_cms = (Y * image).sum() / A
            max_rgb = rgb[int(y_cms-0.5),int(x_cms_circ-0.5),:]
            sc_colors.append(max_rgb)
        elif colors == "weighted_average":
            image = image/image.max()
            image = image.reshape([image.shape[0]*image.shape[1],1])
            mask = image>0.8*image.max()
            weighted_image = image*rgb.reshape([rgb.shape[0]*rgb.shape[1],3])
            weighted_image = weighted_image[mask.squeeze(),:]
            sc_colors.append(np.mean(weighted_image,axis=0))
        elif colors == "max":
            max_rgb = rgb.reshape([-1,3])[(image==image.max()).flatten()] 
            sc_colors.append(max_rgb)
        else:
            raise ValueError(
                f"Unrecognized argument for \'color\'. Valid arguments and \'mean\' and \'max\'"
            )

    res = {
        "chrom": (rgb, sc_chrom),
        "achrom": (achrome_rgb, sc_achrom),
        "foci": sc_colors,
        "domain": (X, Y),
        "achromatic_vectors": achromatic_vectors
    }
    return res
    


def load_sc_model(path):
    config_file = glob.glob(path+"/config_*.json")[0]
    with open(config_file) as json_file:
        config = json.load(json_file)

    lca = inference.LCA(
        coeff_lr      = config["coeff_lr"],
        threshold     = config["initial_threshold"],
        n_iter        = config["n_iter"],
        nonnegative = True
    )
    sc = models.SparseCoding(
        inference_method = lca,
        n_basis          = config["n_basis"],
        n_features       = 3,
        dictionary_lr    = config["dict_lr"],
        device           = torch.device("cpu")
    )
    sc.config = config
    dictionary_file = glob.glob(path+"/learned_dictionary.pt")[0]
    sc.load_dictionary(dictionary_file)
    sc.inference_method.threshold = torch.load(dictionary_file+"_threshold.pt",weights_only=False)
    return sc

def load_topographic_sc_model(path):
    config_file = glob.glob(path+"/config_*.json")[0]
    with open(config_file) as json_file:
        config = json.load(json_file)

    sc = models.TopographicSparseCoding(
        n_basis          = config["n_basis"],
        n_features       = 3,
        dictionary_lr    = config["dict_lr"],
        device           = torch.device("cpu"),
        step_size        = config["coeff_lr"],
        sparsity_penalty = config["initial_threshold"],
        n_iterations     = config["n_iter"],
        stride           = config["stride"],
        kernel_size      = config["kernel_size"],
    )
    sc.config = config
    dictionary_file = glob.glob(path+"/learned_dictionary.pt")[0]
    sc.load_dictionary(dictionary_file)
    sc.sparsity_penalty = torch.load(dictionary_file+"_threshold.pt",weights_only=False).to(torch.device("cpu"))
    return sc


def convert_to_one_image(images,nrow=10,padding=20,pad_value=1):
    # images expected of shape (N,H,W,C)
    batch_tensor = images.transpose(0,3,2,1)
    upsampled_rgb_chart = torchvision.utils.make_grid(torch.from_numpy(batch_tensor), nrow=nrow,padding=padding,pad_value=pad_value)
    return upsampled_rgb_chart.numpy().transpose(1,2,0)


def circular_hist(ax, x, bins=16, density=True, offset=0, gaps=True,zorder=1):
    """
    Produce a circular histogram of angles on ax.

    Parameters
    ----------
    ax : matplotlib.axes._subplots.PolarAxesSubplot
        axis instance created with subplot_kw=dict(projection='polar').

    x : array
        Angles to plot, expected in units of radians.

    bins : int, optional
        Defines the number of equal-width bins in the range. The default is 16.

    density : bool, optional
        If True plot frequency proportional to area. If False plot frequency
        proportional to radius. The default is True.

    offset : float, optional
        Sets the offset for the location of the 0 direction in units of
        radians. The default is 0.

    gaps : bool, optional
        Whether to allow gaps between bins. When gaps = False the bins are
        forced to partition the entire [-pi, pi] range. The default is True.

    Returns
    -------
    n : array or list of arrays
        The number of values in each bin.

    bins : array
        The edges of the bins.

    patches : `.BarContainer` or list of a single `.Polygon`
        Container of individual artists used to create the histogram
        or list of such containers if there are multiple input datasets.
    """
    # Wrap angles to [-pi, pi)
    x = (x+np.pi) % (2*np.pi) - np.pi

    # Force bins to partition entire circle
    if not gaps:
        bins = np.linspace(-np.pi, np.pi, num=bins+1)

    # Bin data and record counts
    n, bins = np.histogram(x, bins=bins,density=False)

    # Compute width of each bin
    widths = np.diff(bins)

    # By default plot frequency proportional to area
    if density:
        # Area to assign each bin
        area = n / x.size
        # Calculate corresponding bin radius
        radius = (area/np.pi) ** .5
    # Otherwise plot frequency proportional to radius
    else:
        radius = n

    # Plot data on ax
    patches = ax.bar(bins[:-1], (radius), zorder=zorder, align='edge', width=widths,
                     edgecolor='k', fill=False, linewidth=1)

    # Set the direction of the zero angle
    ax.set_theta_offset(offset)

    # Remove ylabels for area plots (they are mostly obstructive)
    if density:
        ax.set_yticks([])
    ax.set_xticks([0,np.pi/2,np.pi,3*np.pi/2])
    return n, bins, patches


def _calculate_normal_transform(normal: tuple[float, float, float]) -> np.ndarray:
    x, y, z = normal

    a = np.sqrt(x**2 + y**2)
    b = np.sqrt(x**2 + y**2 + z**2)

    return np.array(
        [
            [
                (x**2 * z + y**2 * b) / (a**2 * b),
                x * y * (z - b) / (a**2 * b),
                x / b,
            ],
            [
                x * y * (z - b) / (a**2 * b),
                (x**2 * b + y**2 * z) / (a**2 * b),
                y / b,
            ],
            [-x / b, -y / b, z / b],
        ]
    )


def plot_dkl_colors(fig,ax,whiten_transform,n=50,saturation=3.6,width=0.2,ymax=1,alpha=1):
    directions = np.asarray(np.linspace(0,360,n))
    directions = directions*np.pi/180
    cart_directions = np.zeros([len(directions),3])
    cart_directions[:,1:] = np.asarray(pol2cart(saturation*np.ones_like(directions),directions)).T

    lms = cart_directions@np.linalg.inv(whiten_transform).T + 0.5
    rgb = lms@get_LMS_to_RGB().T

    # Plot each sector
    for i in range(n):
        ax.bar(directions[i], ymax, color=rgb[i], edgecolor='none', width=directions[1] +1e-2,alpha=alpha)

        # Plot each sector
    for i in range(n):
        ax.bar(directions[i], ymax-width, color=np.ones([3]), edgecolor='none', width=directions[1] +1e-1)


def plot_circle_3d(
    ax: plt.Axes,
    center: tuple[float, float, float],
    normal: tuple[float, float, float],
    radius: float,
    npoints: int,
    **kwargs
) -> None:
    t = np.linspace(start=0, stop=2 * np.pi, num=npoints)
    flat_circle = np.array(
        [radius * np.cos(t), radius * np.sin(t), np.zeros(np.shape(t))]
    )

    if np.isclose(normal[0], 0) and np.isclose(normal[1], 0):
        # Transform matrix breaks if normal vector is [0, 0, n]
        tilted_circle = flat_circle
    else:
        Nt = _calculate_normal_transform(normal=normal)
        tilted_circle = np.matmul(Nt, flat_circle)

    circle = tilted_circle + np.expand_dims(center, axis=1)

    ax.plot(xs=circle[0], ys=circle[1], zs=circle[2], **kwargs)


def _calculate_normal_transform(normal: tuple[float, float, float]) -> np.ndarray:
    x, y, z = normal

    a = np.sqrt(x**2 + y**2)
    b = np.sqrt(x**2 + y**2 + z**2)

    return np.array(
        [
            [
                (x**2 * z + y**2 * b) / (a**2 * b),
                x * y * (z - b) / (a**2 * b),
                x / b,
            ],
            [
                x * y * (z - b) / (a**2 * b),
                (x**2 * b + y**2 * z) / (a**2 * b),
                y / b,
            ],
            [-x / b, -y / b, z / b],
        ]
    )


class Arrow3D(FancyArrowPatch):

    def __init__(self, x, y, z, dx, dy, dz, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._xyz = (x, y, z)
        self._dxdydz = (dx, dy, dz)

    def draw(self, renderer):
        x1, y1, z1 = self._xyz
        dx, dy, dz = self._dxdydz
        x2, y2, z2 = (x1 + dx, y1 + dy, z1 + dz)

        xs, ys, zs = proj_transform((x1, x2), (y1, y2), (z1, z2), self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        super().draw(renderer)
        
    def do_3d_projection(self, renderer=None):
        x1, y1, z1 = self._xyz
        dx, dy, dz = self._dxdydz
        x2, y2, z2 = (x1 + dx, y1 + dy, z1 + dz)

        xs, ys, zs = proj_transform((x1, x2), (y1, y2), (z1, z2), self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))

        return np.min(zs) 


def _arrow3D(ax, x, y, z, dx, dy, dz, *args, **kwargs):
    '''Add an 3d arrow to an `Axes3D` instance.'''

    arrow = Arrow3D(x, y, z, dx, dy, dz, *args, **kwargs)
    ax.add_artist(arrow)
setattr(Axes3D, 'arrow3D', _arrow3D)

def scale_dictionary(x):
    return 0.5*(x/x.abs().max()+1)
    