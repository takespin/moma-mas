# code

Back to [top](../README.md)

---

### Introduction
- Here we share some codes we wrote for data analysis. They include fitting and similarity tests, as we detailed in our paper (J. Magn. Reson. xxx, xxxx (2027)). 

##### `fitting.py` 
<img src="./sshot1.png" alt="sshot1" width="300px"><br>
- This extracts an array of complex spinning sidebands from one or more experimental solid-state NMR spectra obtained under magic angle spinning (MAS).
- In oriented systems, such as magnetically oriented microcrystal arrays (MOMAs), single crystals, stretched polymers, etc., the spinning sidebands no longer possess a common phase, as depicted in the above figure. This is the very feature that we exploit in this and related works to extract information as to the orientation of the spin interaction with respect to the crystallographic axis system.
- We assume that the data to be processed are acquired with such a moderate spinning rate that shows spinning sidebands as well as the centerband.

##### similarity test

##### similarity map

---

### fitting.py
- The aim is to obtain complex spinning sidebands, as discussed in the paper, from one or more NMR spectra composed of a number of spinning sidebands.
- This program reads a text .csv file formatted as follows:
- 1st column: x coordinate in ppm in descending order.
- 2nd column: the intensity of the in-phase (real) component of the spectrum.
- 3rd column: the intensity of the quadrature (imaginary) component.
- You can add more NMR spectra by adding columns in the same way. An example with the file name [./fit1/su-1-1/complex_nmr_data.csv](./fit1/su-1-1/complex_nmr_data.csv) contains 20 separate spectra obtained under the same conditions except for the incremented initial rotor phase at the moment of FID acquisition.