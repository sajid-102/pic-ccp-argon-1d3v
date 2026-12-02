# CUDA PIC-MCC Simulation of an Argon CCP

A CUDA implementation of a one-dimensional, three-velocity-component
(1D3V), electrostatic particle-in-cell model with Monte Carlo collisions
(PIC-MCC) for a radio-frequency capacitively coupled argon plasma (CCP).
The model studies plasma behavior relevant to semiconductor processing;
it does not predict quantitative etch rates or feature evolution.

## Browse the project

- [CUDA solver](src/pic1d3v_ccp_gap1_920m_balance_xs.cu)
- [Technical report](docs/PIC_CCP_model_report.pdf)
- [Archived simulation outputs](results/archive/)

## Inputs and outputs

The solver reads tabulated argon collision cross sections. For a run
launched from the repository root with the CSV in `data/`, pass
`xsfile=data/ar_xs_phelps.csv` to the executable.

The archived outputs include cycle-resolved particle balance and
electrode voltage, spatial profiles, wall-impact histograms, and a
run summary.

## Run provenance

The report describes an earlier configuration with placeholder collision
data. The current source reads tabulated cross sections. The archived
outputs are included for inspection and are not presented as a verified
reproduction of the report.