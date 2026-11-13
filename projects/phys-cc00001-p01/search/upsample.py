"""Split every source symbol into k equal copies: same distribution, finer resolution for the LP."""
import sys
import numpy as np
z = np.load(sys.argv[1]); k = int(sys.argv[3])
up = lambda R: np.repeat(np.repeat(R, k, axis=0), k, axis=1)
np.savez(sys.argv[2], RA=up(z["RA"]), RB=up(z["RB"]), RC=up(z["RC"]))
