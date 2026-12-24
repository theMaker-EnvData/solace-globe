"""Constants of the model and of the station analysis. Gases in ppb, particles in ug m-3, hours counted from EPOCH (UTC)."""
import numpy as np

EPOCH = np.datetime64("2021-12-01T00")
EARTH_RADIUS = 6371.0  # km
SPECIES = ("O3", "NO2", "PM25", "PM10")  # surface fields
OBSERVED = SPECIES + ("SPM",)  # rows of the observation array; SPM is the suspended particulate matter measured in Japan
N_SEA = 10  # sea basins, the last region numbers

# station analysis: correlation length (km) and variance of the small-scale part plus the observation error, relative to the large-scale variance
COVARIANCE = {"O3": (137.0, 0.130 + 0.165), "NO2": (75.0, 0.295 + 0.298), "PM25": (104.4, 0.080 + 0.139), "PM10": (115.5, 0.054 + 0.139)}
MIN_STATIONS = 10  # fewer reporting stations give no analysis

# layers above the boundary layer, m
DEPTH = (1000.0, 1500.0)

# diffusion: (0.4 x 30 km)^2 |D| from the deformation D of the wind, plus 0.1 w* h from convection over land
MIXING_LENGTH = 0.4 * 30.0e3  # m
CONVECTIVE = 0.1
MAX_DIFFUSIVITY = 2.0e4  # m2 s-1

# exchange between the layers: bounds and starting values of the learned coefficients
EXCHANGE = {"entrain": (0.0, 1.0, 0.2076), "detrain": (0.0, 1.0, 0.5619), "mix": (0.0, 0.2, 0.0341), "mix_sinking": (0.0, 2.0, 0.1251)}

# dust: emission C S u10^2 max(u10 - ut, 0), sizes below 2.5 um and 2.5-10 um
DUST_C, DUST_THRESHOLD = 0.07, 6.0  # ut in m s-1
DUST_SHARE = (0.45, 2.0 * 0.55)
DUST_SETTLING = (0.0005, 0.005)  # m s-1
DUST_DEPOSITION = 0.002  # m s-1
DUST_MIXING = 0.03  # between the two upper layers, per hour
DUST_WASHOUT = 0.5e-4  # s-1 (mm h-1)^-0.8
SMOKE_WASHOUT = 1.0e-4

# smoke: burnt dry matter per fire radiative energy, emission factors, overall factor
FUEL_PER_ENERGY = 0.368  # kg MJ-1
SMOKE_FACTORS = (12.8, 7.17, 7.17, 7.17, 7.17, 6.26)  # g kg-1: forest, shrub, savanna, grass, wetland, cropland
SMOKE_SCALE = 2.0
FIRE_DECAY = 24.0  # h

# alert limits used for the scores
ALERT = {"PM25": 75.0, "PM10": 150.0, "O3": 60.0, "NO2": 50.0}


def hour_of(time):
    """hours since EPOCH of a time (string or datetime64)."""
    return int((np.datetime64(time) - EPOCH) / np.timedelta64(1, "h"))


def time_of(hour):
    return EPOCH + np.timedelta64(int(hour), "h")


def calendar(hour):
    """(hour of the day, day of the year, weekday with Monday = 0) in UTC."""
    t = time_of(hour)
    day = t.astype("datetime64[D]")
    return int((t - day) / np.timedelta64(1, "h")), int((day - day.astype("datetime64[Y]")) / np.timedelta64(1, "D")) + 1, int((day.astype(int) + 3) % 7)
