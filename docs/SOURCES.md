# Data sources

| Source | Link | License | What we use | Where | Status |
|---|---|---|---|---|---|
| VED — Vehicle Energy Dataset (Oh, LeBlanc, Peng, IEEE T-ITS 2020) | https://github.com/gsoh/VED | Apache 2.0 | real EV/PHEV driving profiles: current, voltage, SOC, speed, GPS, outside temperature | `data/raw/ved`, `data/processed/ved_ev*` | ✅ `backend/data/fetch_data.py` |
| BMW i3 Battery and Heating Data in Real Driving Cycles (Steinstraeter, Buberger, Trifonov, TU Munich) | https://ieee-dataport.org/open-access/battery-and-heating-data-real-driving-cycles, DOI 10.21227/6jr9-5235 | Open Access (IEEE DataPort) | 70 trips at 10 Hz: battery current, voltage, temperature, elevation, heating circuit | `data/raw/bmw_i3`, `data/processed/bmw_i3*` | ✅ `backend/data/parse_external.py` |
| LG 18650HG2 Li-ion Battery Data (Kollmeyer, Naguib, Skells, McMaster University, 2020) | https://data.mendeley.com/datasets/b5mj79w5w9/2, DOI 10.17632/b5mj79w5w9.2 | Mendeley Data — see license on the dataset page | lab cycles of a 3 Ah NMC cell at −20…+40 °C | `data/raw/lg_hg2`, `data/processed/lg_hg2` | ✅ `backend/data/parse_lg_dataset.py` |
| NASA PCoE Battery Data Set (B. Saha, K. Goebel, 2007) | https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip | NASA public data, no separate license stated | 18650 cell aging: capacity, Re, Rct per cycle at 4 / 24 / 43 °C | `data/raw/nasa_battery`, `data/processed/nasa_*` | ✅ `backend/data/parse_external.py` |
| Open-Meteo Elevation API | https://open-meteo.com/en/docs/elevation-api | CC BY 4.0 (data), free for non-commercial use | elevation along GPS tracks | `elevation_m` in the sample | ✅ `backend/data/fetch_data.py` |
| Open-Meteo Historical Weather API | https://open-meteo.com/en/docs/historical-weather-api | CC BY 4.0 | hourly weather during trips | `data/raw/weather` | ✅ `backend/data/fetch_data.py` |
| PyBaMM (cell parameters, e.g. Chen2020 / LG M50) | https://github.com/pybamm-team/PyBaMM | BSD-3-Clause | NMC cell parameters for the simulator | simulator code | ⏳ planned |

## Citations

- G. Oh, D. J. LeBlanc, H. Peng, "Vehicle Energy Dataset (VED), A Large-Scale Dataset for Vehicle Energy Consumption Research," IEEE Transactions on Intelligent Transportation Systems, 2020, doi:10.1109/TITS.2020.3035596.
- M. Steinstraeter, J. Buberger, D. Trifonov, "Battery and Heating Data in Real Driving Cycles," IEEE DataPort, 2020, doi:10.21227/6jr9-5235.
- P. Kollmeyer, M. Naguib, M. Skells, "LG 18650HG2 Li-ion Battery Data," Mendeley Data, V2, 2020, doi:10.17632/b5mj79w5w9.2.
- B. Saha and K. Goebel (2007). "Battery Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
- Weather and elevation data by Open-Meteo.com.
