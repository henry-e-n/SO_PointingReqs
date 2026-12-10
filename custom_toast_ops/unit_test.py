# Minimal, non-physical TOAST "simulation" for testing pointing operators.
# Builds one observation with fake boresight pointing in shared_data
# (boresight_azel and boresight_radec, shape (n_samples, 4) quaternions),
# applies PointingOffset, and prints how much the pointing changed.

# %%
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
import seaborn as sns
import toast
import toast.qarray as qa
from toast.observation import default_values as defaults
from toast.instrument import GroundSite
from toast.instrument_sim import fake_hexagon_focalplane
import sotodlib.toast.ops as soops
import pandas as pd 

# Make custom_toast_ops importable
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo not in sys.path:
    sys.path.append(repo)
from custom_toast_ops import PointingOffset

# %%
def make_toy_data(n_samples=1000, rate=10.0):
    """Return a toast.Data with one observation holding fake boresight pointing."""
    focalplane = fake_hexagon_focalplane(
        n_pix=7,
        width=1.0 * u.degree,
        sample_rate=rate * u.Hz,
        fwhm=30.0 * u.arcmin,
    )
    site = GroundSite("Atacama", "-22:57:30", "-67:47:10", 5200.0 * u.meter)
    telescope = toast.Telescope("toy", focalplane=focalplane, site=site)

    comm = toast.Comm()  # serial, no MPI needed
    data = toast.Data(comm)
    ob = toast.Observation(comm, telescope, n_samples, name="toy_ob")

    # Timestamps
    ob.shared.create_column(defaults.times, shape=(n_samples,), dtype=np.float64)
    t = np.arange(n_samples) / rate
    ob.shared[defaults.times].set(t if ob.comm_col_rank == 0 else None, fromrank=0)

    # Fake pointing: constant-speed azimuth scan at fixed elevation,
    # with a slow drift in RA/Dec.  Quaternions are (n_samples, 4).
    az = np.radians(30.0) * np.sin(2 * np.pi * t / 100.0)
    el = np.full(n_samples, np.radians(50.0))
    ra = np.radians(10.0) + np.radians(0.01) * t
    dec = np.full(n_samples, np.radians(-30.0))
    psi = np.zeros(n_samples)

    q_azel = qa.from_lonlat_angles(-az, el, psi)
    q_radec = qa.from_lonlat_angles(ra, dec, psi)

    for key, q in ((defaults.boresight_azel, q_azel), (defaults.boresight_radec, q_radec)):
        ob.shared.create_column(key, shape=(n_samples, 4), dtype=np.float64)
        ob.shared[key].set(q if ob.comm_col_rank == 0 else None, fromrank=0)

    data.obs.append(ob)
    return data

# %%
def plot_residuals(ob, title=""):
    boresight_arr = np.array(ob.shared["boresight_azel"])
    jitter_arr = np.array(ob.shared["boresight_azel_jitter"])
    slc = slice(0, 10000, 1)

    bquat = np.array(boresight_arr[slc, :])
    qbang = np.zeros((3, bquat.shape[0]), dtype=np.float64)
    qbang[0], qbang[1], qbang[2] = qa.to_lonlat_angles(bquat)
    qbang[0] *= 180.0 / np.pi
    qbang[1] *= 180.0 / np.pi

    oquat = np.array(jitter_arr[slc, :])
    obang = np.zeros((3, oquat.shape[0]), dtype=np.float64)
    obang[0], obang[1], obang[2] = qa.to_lonlat_angles(oquat)
    obang[0] *= 180.0 / np.pi
    obang[1] *= 180.0 / np.pi


    fig, axs = plt.subplots(2, 1, figsize=(16,8))
    # axs[0].plot(qbang[0], label="Nominal")
    axs[0].plot(obang[0] - qbang[0], label="Residual")
    axs[0].legend()
    # axs[0].set_xlabel("Time Index")
    axs[0].set_ylabel("Lon (deg)")
    axs[0].set_ylim(-1.5/60,1.5/60)

    axs[1].plot()
    axs[1].plot(obang[1] - qbang[1])
    axs[1].set_xlabel("Time Index")
    axs[1].set_ylabel("Lat (deg)")
    axs[1].set_ylim(-1.5/60,1.5/60)
    plt.suptitle(title)
    plt.show()

    fig, axs = plt.subplots(1, 1, figsize=(8,8))
    axs.scatter(obang[0] - qbang[0], obang[1] - qbang[1], label="Residual", marker='.')
    axs.legend()
    axs.set_xlabel("Lon (deg)")
    axs.set_ylabel("Lat (deg)")
    axs.set_ylim(-1/60,1/60)
    axs.set_xlim(-1/60,1/60)
    plt.suptitle(title)
    plt.show()

    # Plot a density map
    residual_df = pd.DataFrame({"Lon" : obang[0] - qbang[0], "Lat": obang[1] - qbang[1]})
    sns.jointplot(x=residual_df.Lon, y=residual_df.Lat, kind='kde', cmap='Blues', fill=True)
    plt.xlabel(r"$\Delta$ Longitude")
    plt.ylabel(r"$\Delta$ Latitude")

# %%
operators = [
    soops.PointingJitter(),
    soops.PointingJitter(
        dxi=30.0
    ),
    soops.PointingJitter(
        sigma_az=30.0
    ),
    soops.PointingJitter(
        sigma_r=30.0,
    ),
    soops.PointingJitter(
        sigma_az=30.0,
        sigma_el=30.0
    )
]
for operator in operators:
    try:
        print(f"Running operator with {operator.method} method")
        data = make_toy_data()
        ob = data.obs[0]
        before = {
            k: np.array(ob.shared[k].data)
            for k in (defaults.boresight_azel, defaults.boresight_radec)
        }

        operator.apply(data)

        plot_residuals(ob)
    except ValueError as e:
        print(f"Value Error: {e}")