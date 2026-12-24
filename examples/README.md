# Packaged forecast

`2024-01-07T00/case.npz` holds the input of the forecast from 7 January 2024, 00 UTC, the first evaluation start of the paper:

- weather of 24 hours from ERA5, every fourth point of its grid (1°),
- the 30-day means, the values of the start hour and the Ox of the last afternoon at the stations listed below,
- the CAMS global reanalysis (EAC4) of the same hours on its grid of 0.75°,
- the observations of the next 24 hours at the withheld ones of these stations.

It contains the 7,648 of the 13,326 stations of the paper whose terms allow their values to be passed on, 909 of them withheld.
Where the paper used other stations, this forecast starts from the reanalysis, so its numbers are not those of the paper.

`2024-01-07T00/expected.npz` holds the forecast at all withheld stations, with the reanalysis (`standard`) and without it
(`without_reanalysis`).

## Sources of the station values

The values are means and single hours computed from the hourly data of these sources, and stay under their terms:

| Source | Stations | Terms |
|---|---|---|
| European Environment Agency (EEA) | 4,525 | CC BY 4.0 |
| Federal, state, local and tribal air quality agencies and the EPA AirNow programme. The data are preliminary and not fully verified or validated. | 2,598 | AirNow Data Exchange Guidelines |
| Ministry of Environment, Taiwan | 77 | Open Government Data License, version 1.0 |
| © State of New South Wales (Department of Climate Change, Energy, the Environment and Water) | 58 | CC BY 4.0 |
| Environmental Protection Department, Government of the Hong Kong Special Administrative Region, DATA.GOV.HK | 14 | Terms and conditions of DATA.GOV.HK |
| Sinaica Mexico, through OpenAQ | 120 | Terms of free use of datos.gob.mx |
| London Air Quality Network and DEFRA, through OpenAQ | 120 | Open Government Licence |
| Queensland, Tasmania, South Australia EPA and the Republic of Cyprus Department of Labor Inspection, through OpenAQ | 91 | CC BY-SA 4.0 |
| Environment Canterbury, Waikato Regional Council, Slovenian Environment Agency and GeoHealth, through OpenAQ | 25 | CC BY 4.0 |
| GIOS, Poland, through OpenAQ | 16 | Terms of service of GIOS |
| Buenos Aires, through OpenAQ | 3 | CC BY 2.5 |
| Catalonia Medi Ambient i Sostenibilitat, through OpenAQ | 1 | CC0 1.0 |

## Weather and reanalysis

Contains modified Copernicus Climate Change Service information (2024) and modified Copernicus Atmosphere Monitoring Service
information (2023-2024). Neither the European Commission nor ECMWF is responsible for any use that may be made of it.
