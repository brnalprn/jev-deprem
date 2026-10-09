# Place names of Turkey

`app/location.py` reads these four files to find the province, district and neighbourhood of a help request.

| File | Rows | Content |
|---|---|---|
| provinces.json | 81 | provinces |
| districts.json | 973 | districts, with their province |
| neighborhoods.json | 32,254 | neighbourhoods (mahalle), with province and district |
| villages.json | 18,183 | villages (köy), with province and district |

Source: the 2025 data set of TurkiyeAPI (github.com/ubeydeozdmr/turkiye-api, `datasets/2025/`), downloaded in
October 2026. The project lists TÜİK MEDAS, PTT postal codes and HGM as its sources. MIT licence; see `LICENSE`.
The files are used unchanged. Names change when neighbourhoods merge or are renamed, so the list should be renewed
before a real deployment.
