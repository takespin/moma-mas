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

### similarity test

`main`