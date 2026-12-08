from pathlib import Path
import pandas as pd
import json
# Nagrania są zapętlone. Sprawdzamy, czy krótszy wariant jest początkiem dłuższego.
root=Path('C:/Users/imiet/Desktop/inżynierka/XIMU3')
result=[]
for folder in ['LewaReka','Ledzwie']:
    frames={n:pd.read_csv(root/folder/f'{n}min.csv') for n in [12,30,60]}
    for short,long in [(12,30),(30,60)]:
        # Pomijamy końcowy wiersz, dodany tylko do uzyskania dokładnego czasu.
        a=frames[short].iloc[:-1].reset_index(drop=True)
        b=frames[long].iloc[:len(a)].reset_index(drop=True)
        result.append({'folder':folder,'short':short,'long':long,'same_prefix_excluding_endpoint':a.equals(b)})
# Zapisujemy sam wynik porównania. Dane pomiarowe pozostają bez zmian.
dest=Path(__file__).resolve().parents[1]/'reports/chapter_7_3/prefix_validation.json'
dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result)
