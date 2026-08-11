import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import pymap3d
from matplotlib.colors import LogNorm

import spacepy.time as spt
import spacepy.coordinates as spc
import spacepy.irbempy as ib

import tqdm


RE = 6.3712e3     #[km]


filepath_bella = r'bella_20260202.mat'
filepath_beata = r'beata_20260202.mat'
bella          = sio.loadmat(filepath_bella, spmatrix=False)
beata          = sio.loadmat(filepath_beata, spmatrix=False)

#EISCAT position (GCS)
lat_EISCAT = 69.5847        #[deg]
lon_EISCAT = 19.2194        #[deg]
alt_EISCAT = 86.28e-3       #[km]

#Azimut, elovation and range of radar measurements
az_bella = bella['az'][0][0]      #[deg]
el_bella = bella['el'][0][0]      #[deg]

az_beata = beata['az'][0][0]      #[deg]
el_beata = beata['el'][0][0]      #[deg]


def altitude_to_slantrange(altitude, el, radar_altitude, Re=RE):
    #Convert elevation from degrees to radians
    el = np.deg2rad(el)   

    #Find radius relative to Earth center
    measurement_radius = Re + altitude          #[km]
    radar_radius       = Re + radar_altitude    #[km]

    '''
    measurement_radius = radar_radius^2 + slant_range^2 + 2*radar_radius*s*sin(el)
    s^2 + 2*measurement_radius*sin(el)*s + (radar_radius**2 - measurement_radius**2) = 0

    Use a=1, b=2*measurement_radius*sin(el) and c=(radar_radius**2 - measurement_radius**2) 
    and solve using quadratic formula.
    '''

    a = 1.0
    #b = 2 * measurement_radius * np.sin(el)
    b = 2 * radar_radius * np.sin(el)
    c = radar_radius**2 - measurement_radius**2

    s = -b + np.sqrt(b**2 - 4*a*c)
    s = s / (2*a)

    return s

def aer_to_lla(az_deg, el_deg, slant_range_km, lat_deg_local, lon_deg_local, alt_local_km):
    slant_range_m           = slant_range_km * 1e3
    alt_local_m             = alt_local_km * 1e3
    lat_deg, lon_deg, alt_m = pymap3d.aer2geodetic(az_deg, el_deg, slant_range_m, lat_deg_local, lon_deg_local, alt_local_m, deg=True)
    
    alt_km = alt_m * 1e-3
    
    return lat_deg, lon_deg, alt_km


#Function that maps measurements to the equatorial plane, following the magnetic field lines
def get_equatorial_coordinates(altitude, elevation, azimuth, time):

    #Convert altitude to slant range
    slant_range = altitude_to_slantrange(altitude, elevation, alt_EISCAT)
    
    #Convert measurements to geodetic coordinates
    lat_deg, lon_deg, alt_km = aer_to_lla(azimuth, elevation, slant_range, lat_EISCAT, lon_EISCAT, alt_EISCAT)


    #Initialize arrays to store the spatial and temporal coordinates
    n_space = len(lat_deg)
    n_time  = len(time)
    total   = n_space*n_time

    R_eq = np.zeros((n_space, n_time)) 
    MLT  = np.zeros((n_space, n_time)) 
    Z_sm = np.zeros((n_space, n_time))

    #Collect spatial and temporal values in the equatorial plane
    with tqdm.tqdm(total=total, desc='Getting equatorial position') as progress:
        for i in range(n_space):
            for j in range(n_time):
                #Current time
                t = spt.Ticktock(str(time[j]), 'ISO')

                #Position at current time, altitude can be in km here!
                position_measurement = spc.Coords([[alt_km[i], lat_deg[i], lon_deg[i]]], 'GDZ', 'sph', ticks=t)

                #Equatorial plane position at current time
                eq = ib.find_magequator(t, position_measurement, extMag='T96')

                #Get GEO coordinates for crossing and convert it to SM (cartesian)
                loci_geo       = eq['loci']
                loci_geo.ticks = t
                loci_sm        = loci_geo.convert('SM', 'car')

                #Store SM coordinates for converting to MLT
                x_RE = loci_sm.data[0, 0]
                y_RE = loci_sm.data[0, 1]
                z_RE = loci_sm.data[0, 2]

                #Get MLT from SM
                R_eq[i, j] = np.sqrt(x_RE**2 + y_RE**2)
                Z_sm[i, j] = z_RE
                phi        = np.arctan2(y_RE, x_RE)
                MLT[i, j]  = (12 + (12*phi/np.pi)) % 24
                

                progress.update(1)

    return R_eq, MLT, Z_sm


#Save the data, as the previous function takes some time to run
def save_data(altitude, elevation, azimuth, time, name='bella'):
    R_eq, MLT, Z_sm = get_equatorial_coordinates(altitude, elevation, azimuth, time)

    np.savez(f'{name}.npz',
             R_eq = R_eq,
             MLT  = MLT,
             Z_sm = Z_sm,             
             time = time,
             lat  = lat_EISCAT,
             lon  = lon_EISCAT,
             alt  = alt_EISCAT)
    

def plot_MLT_clock(MLT, R_eq, ne, log_ne=True, ne_lim=None, mlt_window=None, savefig=False):
    MLT_flat  = np.asarray(MLT).flatten()
    R_eq_flat = np.asarray(R_eq).flatten()
    ne_flat   = np.asarray(ne).flatten()

    good          = np.isfinite(MLT_flat) & np.isfinite(R_eq_flat) & np.isfinite(ne_flat) & (ne_flat > 0)
    MLT_filtered  = MLT_flat[good]
    R_eq_filtered = R_eq_flat[good]
    ne_filtered   = ne_flat[good]

    if ne_lim is not None:
        ne_filtered = np.clip(ne_filtered, ne_lim[0], ne_lim[1])

    #Convert MLT to polar angle
    theta       = 2 * np.pi * MLT_filtered / 24.0
    theta_plot  = theta.copy()

    if mlt_window is not None:
        mlt_start, mlt_end = mlt_window

        theta_start = 2 * np.pi * mlt_start / 24.0
        theta_end   = 2 * np.pi * mlt_end   / 24.0

        # handle wrap (e.g. 18–24)
        if mlt_start > mlt_end:
            theta_end += 2 * np.pi

        # shift everything so window starts at 0
        theta_plot = theta_plot - theta_start

        # wrap into visible sector
        theta_plot = np.mod(theta_plot, 2 * np.pi)
    
    fig, ax = plt.subplots(figsize=(7, 6), subplot_kw={"projection": "polar"})
    

    norm = LogNorm(vmin=np.nanmin(ne_filtered), vmax=np.nanmax(ne_filtered))
    
    if log_ne:
        sc = ax.scatter(theta_plot, R_eq_filtered, c=ne_filtered, s=10, cmap="turbo", norm=norm)
    else:
        sc = ax.scatter(theta_plot, R_eq_filtered, c=ne_filtered, s=10, cmap="turbo")
    

    #Format main axis
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)

    if mlt_window is not None:
        ax.set_thetamin(0)
        ax.set_thetamax(2*np.pi)

    #Add labels
    hours = np.arange(24)
    ax.set_xticks(2 * np.pi * hours / 24.0)
    ax.set_xticklabels([f'{h:02d}' for h in hours])

    ax.set_title("XY-plane view of electron density mapped to magnetic equator", pad=20)
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(sc, ax=ax, pad=0.10)
    cbar.set_label("log10 Ne" if log_ne else "Ne")

    plt.tight_layout()
    if savefig:
        plt.savefig("figures/MLT_clock_plot.png", dpi=300)
    plt.show()


def plot_MLT_corners(MLT, R_eq):
    MLT  = np.asarray(MLT)
    R_eq = np.asarray(R_eq)

    # Four corners: [height index, time index]
    corners = {
        "Bottom left" : ( 0,  0),
        "Bottom right": ( 0, -1),
        "Top left"    : (-1,  0),
        "Top right"   : (-1, -1)
        }

    colors = {
        "Bottom left" : "red",
        "Bottom right": "blue",
        "Top left"    : "green",
        "Top right"   : "orange",
        }

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})

    for label, (ih, it) in corners.items():
        mlt = MLT[ih, it]
        r   = R_eq[ih, it]

        theta = 2 * np.pi * mlt / 24.0

        ax.scatter(theta, r, s=120, color=colors[label], label=f"{label}: MLT={mlt:.2f}, R={r:.2f}")

    #Plot with 00 at the bottom, increase clockwise
    ax.set_theta_zero_location("E")   
    ax.set_theta_direction(-1)        

    ax.set_xticks(2 * np.pi * np.array([0, 6, 12, 18]) / 24.0)
    ax.set_xticklabels(["00", "06", "12", "18"])

    ax.set_title("Mapping orientation", pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.10))

    plt.tight_layout()
    plt.show()


def run_result(exp=bella, name='bella', parameter='ne'):
    save_data(exp['h'], exp['el'], exp['az'], exp['t'], name=name)
    EQ_data = np.load(f'{name}.npz')
    plot_MLT_clock(EQ_data['MLT'], EQ_data['R_eq'], exp[parameter], log_ne=False)
    plot_MLT_corners(EQ_data['MLT'], EQ_data['R_eq'])

run_result()