# code

Back to [top](../README.md)

---

### Introduction
- Here we share some codes we wrote for data analysis. They include fitting and similarity tests, as we detailed in our paper. 

### complex spinning sidebands

<img src="./sshot1.png" alt="sshot1" width="300px"><br>
- This extracts an array of complex spinning sidebands from one or more experimental solid-state NMR spectra obtained under magic angle spinning (MAS).
- In oriented systems, such as magnetically oriented microcrystal arrays (MOMAs), single crystals, stretched polymers, etc., the spinning sidebands no longer possess a common phase, as depicted in the above figure. This is the very feature that we exploit in this and related works to extract information as to the orientation of the spin interaction with respect to the crystallographic axis system.
- We assume that the data to be processed are acquired with such a moderate spinning rate that shows spinning sidebands as well as the centerband.


#### `fitting_simplified.py`, a revised version of `fitting.py`
- The aim is to obtain complex spinning sidebands, as discussed in the paper, from one or more NMR spectra composed of a number of spinning sidebands.
- This program reads a text .csv file formatted as follows:
- 1st column: x coordinate in ppm in descending order.
- 2nd column: the intensity of the in-phase (real) component of the spectrum.
- 3rd column: the intensity of the quadrature (imaginary) component.
- You can add more NMR spectra by adding columns in the same way. An example with the file name [./fit1/su-1-1/complex_nmr_data.csv](./fit1/su-1-1/complex_nmr_data.csv) contains 20 separate spectra obtained under the same conditions except for the incremented initial rotor phase at the moment of FID acquisition.


##### An example `fit1/su-1-1`
- python code: `fitting_simplified.py` 
- An optional python code `fitting.py` also generates graph images, which will not be used for the following similarity test but may be useful for checking if the complex spinning sidebands have successfully been extracted.
- sample data: `complex_nmr_data.csv`
- The parameters are specified in the .py file. In this example...
- The data to be analyzed is in the file named `complex_nmr_data.csv`.
- The name of the directory produced after implementation is `complex_fit_output`.
- The centerband is at 178.33 ppm (`CENTER_PPM=178.33`) and the interval between the nearest spinning sidebands is 10 ppm (`SB_INTERVAL = 10`).
- We are going to analyze the spinning sidebands of the order ranging from -5 to 5 (`MAX_SIDEBAND_ORDER = 5`).

```
INPUT_CSV = "complex_nmr_data.csv"
OUTPUT_DIR = "complex_fit_output"

CENTER_PPM = 178.33
SB_INTERVAL = 10                 # initial value of the interval between the nearest spinning sidebands in ppm
MAX_SIDEBAND_ORDER = 5
```

- When we implement the program by typing `pyrhon3 ./fitting_simplified.py` in a terminal, we get a response as:

```
$python3 ./fitting_simplified.py
found pairs: ['00', '01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19']
pair00: preliminary sigma=0.2, shift=-0.176340, SB delta=-0.050000 ppm
pair01: preliminary sigma=0.2, shift=-0.166531, SB delta=-0.029461 ppm
pair02: preliminary sigma=0.2, shift=-0.177883, SB delta=-0.032699 ppm
pair03: preliminary sigma=0.2, shift=-0.153353, SB delta=-0.050000 ppm
pair04: preliminary sigma=0.2, shift=-0.099416, SB delta=-0.050000 ppm
pair05: preliminary sigma=0.2, shift=-0.134340, SB delta=-0.050000 ppm
pair06: preliminary sigma=0.2, shift=-0.173888, SB delta=-0.042561 ppm
pair07: preliminary sigma=0.2, shift=-0.174166, SB delta=-0.040737 ppm
pair08: preliminary sigma=0.2, shift=-0.170136, SB delta=-0.047260 ppm
pair09: preliminary sigma=0.2, shift=-0.190836, SB delta=-0.044221 ppm
pair10: preliminary sigma=0.2, shift=-0.268876, SB delta=-0.050000 ppm
pair11: preliminary sigma=0.2, shift=-0.367033, SB delta=-0.050000 ppm
pair12: preliminary sigma=0.2, shift=-0.364384, SB delta=-0.050000 ppm
pair13: preliminary sigma=0.2, shift=-0.353539, SB delta=-0.050000 ppm
pair14: preliminary sigma=0.2, shift=-0.294723, SB delta=-0.050000 ppm
pair15: preliminary sigma=0.2, shift=-0.239268, SB delta=-0.050000 ppm
pair16: preliminary sigma=0.2, shift=-0.181168, SB delta=-0.049311 ppm
pair17: preliminary sigma=0.2, shift=-0.175022, SB delta=-0.033940 ppm
pair18: preliminary sigma=0.2, shift=-0.181910, SB delta=-0.037040 ppm
pair19: preliminary sigma=0.2, shift=-0.175289, SB delta=-0.041102 ppm
common_sigma = 0.2 (median of 20 pairs)
pair00: final shift=-0.152521, SB interval=9.95000661, R2_complex=0.970446
pair01: final shift=-0.104067, SB interval=9.98395914, R2_complex=0.972440
pair02: final shift=-0.118775, SB interval=9.97686888, R2_complex=0.968232
pair03: final shift=-0.062779, SB interval=9.95084945, R2_complex=0.938821
pair04: final shift=+0.008616, SB interval=9.95000661, R2_complex=0.897614
pair05: final shift=-0.070581, SB interval=9.95000661, R2_complex=0.927465
pair06: final shift=-0.159388, SB interval=9.95873384, R2_complex=0.972194
pair07: final shift=-0.107688, SB interval=9.97121203, R2_complex=0.965440
pair08: final shift=-0.218697, SB interval=9.95925284, R2_complex=0.967736
pair09: final shift=-0.327036, SB interval=9.98336490, R2_complex=0.947824
pair10: final shift=-0.457488, SB interval=9.98297551, R2_complex=0.898705
pair11: final shift=-0.499934, SB interval=9.97505574, R2_complex=0.935007
pair12: final shift=-0.499934, SB interval=9.97715034, R2_complex=0.941553
pair13: final shift=-0.499934, SB interval=9.97754675, R2_complex=0.931346
pair14: final shift=-0.473245, SB interval=9.98144838, R2_complex=0.898510
pair15: final shift=-0.337474, SB interval=9.95000661, R2_complex=0.907275
pair16: final shift=-0.209494, SB interval=9.95262334, R2_complex=0.967286
pair17: final shift=-0.158899, SB interval=9.96702757, R2_complex=0.966663
pair18: final shift=-0.121338, SB interval=9.97357622, R2_complex=0.964487
pair19: final shift=-0.147374, SB interval=9.96138212, R2_complex=0.978010
wrote: complex_fit_spectra.csv
wrote: complex_fit_coefficients.csv
wrote: complex_fit_R2.csv
wrote: SB0_intensity.csv
wrote: SB1_intensity.csv
wrote: SB2_intensity.csv
wrote: SB3_intensity.csv
wrote: SB4_intensity.csv
wrote: SB5_intensity.csv
wrote: SB0_phase.csv
wrote: SB1_phase.csv
wrote: SB2_phase.csv
wrote: SB3_phase.csv
wrote: SB4_phase.csv
wrote: SB5_phase.csv
finished(Ｔ▽Ｔ): 20/20 final fitted pairs, output directory: complex_fit_output

```

- In the following similarity test, we analyze the complex spinning sidebands of the orders ranging from -3 to 3, in which case `SB3_intensity.csv` and `SB3_phase.csv` will be analyzed.

---

### similarity test

- In directory `similarity-test` included are the source codes, `main.py` and `Numba.py`, for the similarity test and three separate data set of the complex spinning sidebands generated according to the procedured described in the above section.
- The three data were actually used to produce in our publised paper for determining the Euler angles connecting the PAS of the 13C chemical shift tensor at the carboxyl site and the crystallographic axis system of L-alanine.
- Each data is associated with a pair of files that contains the intensity and the phase.
- $(\theta, \phi)=(30^{\circ},20^{\circ})$: `SB3_intensity_su-1.csv`, `SB3_phase_su-1.csv`
- $(\theta, \phi)=(45^{\circ},30^{\circ})$: `SB3_intensity_su-2.csv`, `SB3_phase_su-2.csv`
- $(\theta, \phi)=(90^{\circ},90^{\circ})$: `SB3_intensity_su-3.csv`, `SB3_phase_su-3.csv`


#### implementation example
```
python3 main.py 
 Multi-experiment NMR orientation search (～￣▽￣)～
Euler convention: active ZYZ, R=Rz(alpha)@Ry(beta)@Rz(gamma), action order gamma->beta->alpha
  experiment_su-1: initial (phi,theta)=(20.000, 30.000) deg, MAS=1000.0 Hz
  experiment_su-2: initial (phi,theta)=(30.000, 45.000) deg, MAS=1000.0 Hz
  experiment_su-3: initial (phi,theta)=(90.000, 90.000) deg, MAS=1000.0 Hz

[Stage 1] comprehensive search (only once!)
  PC orientations: raw=737,100 -> unique=45,306
  best combined similarity = 0.905744180358

[Adaptive cycle 1/100]
  PC : combined=0.911733172677, move=(2.0000, 0.5000, 0.0000) deg, half=(4.0000, 2.0000, 4.0000), step=(0.5000, 0.5000, 0.5000), central=False, central_streak=0/2, shrunk=False, stable_streak=0/2
  CR : combined=0.928066843416, max_move=(1.0000, 3.0000, 2.0000) deg, half=(5.0000, 5.0000, 5.0000), step=(1.0000, 1.0000, 1.0000), central=False, central_streak=0/2, shrunk=False, stable_streak=0/2

[Adaptive cycle 2/100]
  PC : combined=0.929474112322, move=(-1.0000, 0.0000, 0.0000) deg, half=(4.0000, 2.0000, 4.0000), step=(0.5000, 0.5000, 0.5000), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2
  CR : combined=0.929707781774, max_move=(0.0000, 1.0000, 1.0000) deg, half=(5.0000, 5.0000, 5.0000), step=(1.0000, 1.0000, 1.0000), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2

[Adaptive cycle 3/100]
  PC : combined=0.929869357038, move=(-0.5000, 0.0000, 0.0000) deg, half=(2.0000, 1.0000, 2.0000), step=(0.2500, 0.2500, 0.2500), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2
  CR : combined=0.929960879109, max_move=(1.0000, 0.0000, 1.0000) deg, half=(2.5000, 2.5000, 2.5000), step=(0.5000, 0.5000, 0.5000), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2

[Adaptive cycle 4/100]
  PC : combined=0.930012403635, move=(0.0000, 0.0000, -0.2500) deg, half=(2.0000, 1.0000, 2.0000), step=(0.2500, 0.2500, 0.2500), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2
  CR : combined=0.930417701067, max_move=(0.5000, 0.5000, 0.5000) deg, half=(2.5000, 2.5000, 2.5000), step=(0.5000, 0.5000, 0.5000), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2

[Adaptive cycle 5/100]
  PC : combined=0.930443880350, move=(0.2500, 0.0000, 0.0000) deg, half=(1.0000, 0.5000, 1.0000), step=(0.1250, 0.1250, 0.1250), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2
  CR : combined=0.930443880350, max_move=(0.0000, 0.0000, 0.0000) deg, half=(1.2500, 1.2500, 1.2500), step=(0.2500, 0.2500, 0.2500), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2

[Adaptive cycle 6/100]
  PC : combined=0.930456360967, move=(-0.1250, 0.0000, 0.0000) deg, half=(1.0000, 0.5000, 1.0000), step=(0.1250, 0.1250, 0.1250), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2
  CR : combined=0.930513467821, max_move=(0.2500, 0.2500, 0.0000) deg, half=(1.2500, 1.2500, 1.2500), step=(0.2500, 0.2500, 0.2500), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2

[Adaptive cycle 7/100]
  PC : combined=0.930525376486, move=(0.1250, 0.0000, 0.0000) deg, half=(0.5000, 0.2500, 0.5000), step=(0.0625, 0.0625, 0.0625), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2
  CR : combined=0.930530181230, max_move=(0.0000, 0.2500, 0.0000) deg, half=(0.6250, 0.6250, 0.6250), step=(0.1250, 0.1250, 0.1250), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2

[Adaptive cycle 8/100]
  PC : combined=0.930530181230, move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.2500, 0.5000), step=(0.0625, 0.0625, 0.0625), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2
  CR : combined=0.930542411156, max_move=(0.1250, 0.1250, 0.1250) deg, half=(0.6250, 0.6250, 0.6250), step=(0.1250, 0.1250, 0.1250), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2

[Adaptive cycle 9/100]
  PC : combined=0.930542411156, move=(0.0000, 0.0000, 0.0000) deg, half=(0.2500, 0.1250, 0.2500), step=(0.0312, 0.0312, 0.0312), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2
  CR : combined=0.930542411156, max_move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2

[Adaptive cycle 10/100]
  PC : combined=0.930543074586, move=(-0.0312, 0.0000, 0.0312) deg, half=(0.2500, 0.1250, 0.2500), step=(0.0312, 0.0312, 0.0312), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2
  CR : combined=0.930544857248, max_move=(0.0651, 0.0257, 0.1000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=False, stable_streak=1/2

[Adaptive cycle 11/100]
  PC : combined=0.930544857248, move=(0.0000, 0.0000, 0.0000) deg, half=(0.1250, 0.0625, 0.1250), step=(0.0156, 0.0156, 0.0156), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2
  CR : combined=0.930544857248, max_move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=False, stable_streak=2/2

[Adaptive cycle 12/100]
  PC : combined=0.930545004145, move=(-0.0156, 0.0000, 0.0000) deg, half=(0.1250, 0.0625, 0.1250), step=(0.0156, 0.0156, 0.0156), central=True, central_streak=1/2, shrunk=False, stable_streak=0/2
  CR : combined=0.930545004145, max_move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=False, stable_streak=3/2

[Adaptive cycle 13/100]
  PC : combined=0.930545004145, move=(0.0000, 0.0000, 0.0000) deg, half=(0.0800, 0.0400, 0.0800), step=(0.0100, 0.0100, 0.0100), central=True, central_streak=0/2, shrunk=True, stable_streak=0/2
  CR : combined=0.930545004145, max_move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=False, stable_streak=4/2

[Adaptive cycle 14/100]
  PC : combined=0.930545148021, move=(0.0069, 0.0000, -0.0113) deg, half=(0.0800, 0.0400, 0.0800), step=(0.0100, 0.0100, 0.0100), central=True, central_streak=0/2, shrunk=False, stable_streak=0/2
  CR : combined=0.930545148021, max_move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=False, stable_streak=5/2

[Adaptive cycle 15/100]
  PC : combined=0.930545148021, move=(0.0000, 0.0000, 0.0000) deg, half=(0.0800, 0.0400, 0.0800), step=(0.0100, 0.0100, 0.0100), central=True, central_streak=0/2, shrunk=False, stable_streak=1/2
  CR : combined=0.930545148021, max_move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=False, stable_streak=6/2

[Adaptive cycle 16/100]
  PC : combined=0.930545148021, move=(0.0000, 0.0000, 0.0000) deg, half=(0.0800, 0.0400, 0.0800), step=(0.0100, 0.0100, 0.0100), central=True, central_streak=0/2, shrunk=False, stable_streak=2/2
  CR : combined=0.930545148021, max_move=(0.0000, 0.0000, 0.0000) deg, half=(0.5000, 0.5000, 0.5000), step=(0.1000, 0.1000, 0.1000), central=True, central_streak=0/2, shrunk=False, stable_streak=7/2
  All adaptive angle blocks converged at the minimum resolution.

=== Final best result ===
Fitted PC Euler      = (52.710000, 86.500000, 167.770000) deg

Fixed CSA: eta=0.790000, zeta=-70.380000 ppm
combined similarity = 0.930545148021
adaptive cycles = 16
  experiment_su-1: similarity=0.910985448132, (phi,theta)=(16.696275, 32.315442) deg, CR Euler=(alpha,beta,gamma)=(0.000000, 120.800000, 100.300000) deg, gamma_offset=141.900000 deg, phase correction=-139.175648 deg
  experiment_su-2: similarity=0.922274366075, (phi,theta)=(29.374059, 43.551078) deg, CR Euler=(alpha,beta,gamma)=(0.000000, 126.900000, 115.000000) deg, gamma_offset=286.900000 deg, phase correction=-125.685663 deg
  experiment_su-3: similarity=0.958375629854, (phi,theta)=(86.598837, 88.502641) deg, CR Euler=(alpha,beta,gamma)=(0.000000, 93.400000, 178.500000) deg, gamma_offset=95.500000 deg, phase correction=-132.681629 deg

Result TXT saved: /Users/takeda/repos/GitHub/moma-mas/code/similarity-test/result.txt

```