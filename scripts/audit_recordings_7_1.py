"""Sprawdza pliki pomiarowe, bez zmieniania danych i etykiet."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from stimalyzer.imu_pipeline import REQUIRED_COLUMNS, TIMESTAMP, ACC_COLUMNS, GYRO_COLUMNS, estimate_lumbar_offset_s
OUT=ROOT/'reports'/'audit_7_1'
OUT.mkdir(parents=True,exist_ok=True)
manifest=pd.read_csv(ROOT/'data/manifest.csv')
annotations=pd.read_csv(ROOT/'data/annotations.csv')
files=[]; sessions=[]; plots={}
# Sprawdzamy każdą parę z manifestu. Skrypt nie poprawia zapisów ani adnotacji.
for row in manifest.to_dict('records'):
    sid=row['session_id']; pair={}; frecs={}
    for location,key in [('wrist','wrist_path'),('lumbar','lumbar_path')]:
        path=ROOT/row[key]
        rec=dict(session_id=sid,sensor=location,path=row[key],exists=path.exists())
        if not path.exists(): files.append(rec); continue
        raw=pd.read_csv(path); missing=[c for c in REQUIRED_COLUMNS if c not in raw]
        rec.update(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(raw),missing_columns=';'.join(missing))
        if missing:files.append(rec);continue
        # Najpierw zapisujemy błędy oryginału, dopiero potem tworzymy oczyszczoną kopię.
        numeric=raw[REQUIRED_COLUMNS].apply(pd.to_numeric,errors='coerce')
        valid=np.isfinite(numeric.to_numpy()).all(axis=1)
        original_t=numeric.loc[valid,TIMESTAMP].to_numpy(float)
        frame=numeric.loc[valid].sort_values(TIMESTAMP).drop_duplicates(TIMESTAMP).copy()
        ts=frame[TIMESTAMP].to_numpy(float); time=(ts-ts[0])/1e6; delta=np.diff(ts)/1e6
        median=np.median(delta)
        rec.update(invalid_rows=int((~valid).sum()),duplicate_timestamps=int(len(original_t)-len(np.unique(original_t))),backward_steps=int((np.diff(original_t)<0).sum()),valid_unique_rows=len(frame),duration_s=float(time[-1]),median_interval_us=float(median*1e6),rate_hz=float(1/median),max_interval_s=float(delta.max()),intervals_over_1_5median=int((delta>1.5*median).sum()),gaps_over_0_05s=int((delta>0.05).sum()),gaps_over_0_1s=int((delta>0.1).sum()),constant_channels=';'.join(c for c in REQUIRED_COLUMNS[1:] if frame[c].nunique()<2))
        frame['time_s']=time; pair[location]=frame; frecs[location]=rec; files.append(rec)
    s=dict(session_id=sid,participant_id=row['participant_id'],both_files=len(pair)==2,manifest_offset_s=float(row['lumbar_time_offset_s']),manual_correction_history='not recorded',protocol_complete='not established from CSV alone')
    if len(pair)==2:
        w,l=pair['wrist'],pair['lumbar']; off=s['manifest_offset_s']
        # Różnica względem manifestu nie jest pomiarem błędu względem wzorca.
        auto,score=estimate_lumbar_offset_s(w,l)
        shared_start=max(0,off); shared_end=min(w.time_s.iloc[-1],l.time_s.iloc[-1]+off)
        a=annotations[annotations.session_id.eq(sid)]
        s.update(wrist_duration_s=frecs['wrist']['duration_s'],lumbar_duration_s=frecs['lumbar']['duration_s'],shared_duration_s=float(shared_end-shared_start),auto_offset_s=auto,auto_similarity=score,auto_minus_manifest_s=round(auto-off,4),annotations=len(a),invalid_annotation_intervals=int((a.end_s<=a.start_s).sum()),annotations_outside_shared_range=int(((a.start_s<0)|(a.end_s>shared_end-shared_start)).sum()),last_annotation_end_s=float(a.end_s.max()))
        # Szukamy impulsów w pierwszych i ostatnich 25 s wspólnego zapisu.
        # Dopiero porównanie z wideo pozwala stwierdzić, czy to był skok.
        for label,lo,hi in [('start',shared_start,min(shared_end,shared_start+25)),('end',max(shared_start,shared_end-25),shared_end)]:
            for loc,frame,shift in [('wrist',w,0),('lumbar',l,off)]:
                t=frame.time_s.to_numpy()+shift
                v=np.linalg.norm(frame[ACC_COLUMNS].to_numpy(float),axis=1)
                mask=(t>=lo)&(t<=hi); ind=np.flatnonzero(mask)
                j=ind[np.argmax(v[mask])]
                s[f'{label}_{loc}_peak_time_s']=float(t[j]-shared_start)
                s[f'{label}_{loc}_peak_g']=float(v[j])
            s[f'{label}_candidate_peak_difference_s']=s[f'{label}_lumbar_peak_time_s']-s[f'{label}_wrist_peak_time_s']
        plots[sid]={loc:{'time':(f.time_s.to_numpy()+(off if loc=='lumbar' else 0)-shared_start)[::5].tolist(),'acc':np.linalg.norm(f[ACC_COLUMNS].to_numpy(float),axis=1)[::5].tolist()} for loc,f in pair.items()}
        plots[sid]['shared_duration_s']=s['shared_duration_s']
    sessions.append(s)

# Zostawiamy osobne wyniki dla plików i sesji oraz dane do wykresów.
pd.DataFrame(files).to_csv(OUT/'kontrola_30_plikow.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(sessions).to_csv(OUT/'kontrola_15_sesji.csv',index=False,encoding='utf-8-sig')
(OUT/'wykresy_dane.json').write_text(json.dumps(plots),encoding='utf-8')
summary={'sessions':len(sessions),'files':len(files),'missing_files':sum(not f['exists'] for f in files),'invalid_rows':sum(f.get('invalid_rows',0) for f in files),'duplicate_timestamps':sum(f.get('duplicate_timestamps',0) for f in files),'backward_steps':sum(f.get('backward_steps',0) for f in files),'gaps_over_0_05s':sum(f.get('gaps_over_0_05s',0) for f in files),'gaps_over_0_1s':sum(f.get('gaps_over_0_1s',0) for f in files),'rate_range_hz':[min(f['rate_hz'] for f in files),max(f['rate_hz'] for f in files)],'shared_duration_range_s':[min(s['shared_duration_s'] for s in sessions),max(s['shared_duration_s'] for s in sessions)],'max_interval_s':max(f['max_interval_s'] for f in files),'same_hash_groups':len(set(f['sha256'] for f in files)),'annotations_outside_range':sum(s['annotations_outside_shared_range'] for s in sessions)}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print(pd.DataFrame(sessions)[['session_id','manifest_offset_s','auto_offset_s','auto_similarity','auto_minus_manifest_s','start_candidate_peak_difference_s','end_candidate_peak_difference_s']].to_string(index=False))
