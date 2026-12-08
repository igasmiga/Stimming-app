"""Mierzy czas analizy i sprawdza funkcje aplikacji, bez czasu renderowania przeglądarki."""
from pathlib import Path
import sys,json,csv,hashlib,time,platform,os,logging,gc,zipfile,io,importlib.metadata
from datetime import datetime
import numpy as np
import pandas as pd
import psutil

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
OUT=ROOT/'reports'/'chapter_7_3';OUT.mkdir(parents=True,exist_ok=True)
logging.getLogger('streamlit').setLevel(logging.ERROR)
from stimalyzer.imu_pipeline import REQUIRED_COLUMNS,TIMESTAMP
from stimalyzer import web_app as web
from stimalyzer.ximu_import import read_ximu_upload

SOURCE=Path('C:/Users/imiet/Desktop/inżynierka/XIMU3')
quality=[]; timings=[]; functional=[]

# Wyniki zapisujemy na bieżąco, żeby nie stracić zakończonych prób.
def save():
    (OUT/'quality.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'timings.json').write_text(json.dumps(timings,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'functional.json').write_text(json.dumps(functional,ensure_ascii=False,indent=2),encoding='utf-8')
    if timings:pd.DataFrame(timings).to_csv(OUT/'timings.csv',index=False,encoding='utf-8-sig')
def check(name,func):
    try:
        detail=func();functional.append({'test':name,'status':'PASS','detail':str(detail)})
    except Exception as exc:functional.append({'test':name,'status':'FAIL','detail':repr(exc)})
    save()
def expect_error(data,name,contains):
    try:read_ximu_upload(data,name)
    except ValueError as exc:
        assert contains in str(exc),str(exc)
        return str(exc)
    raise AssertionError('No expected error')
def zipped(data):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('export/Inertial.csv',data)
    return b.getvalue()
def result_dict(tup,minutes):
    keys=['wrist','lumbar','fused','episodes','stats','offset','sync_confidence','sync_method','wrist_csv','lumbar_csv','wrist_source','lumbar_source']
    d=dict(zip(keys,tup));d.update(start=datetime(2026,11,23,8),participant_id='TEST',session_id=f'TEST-{minutes}min');return d

# Sprawdzamy spójność czasów i sum, a nie poprawność rozpoznania ruchów.
def consistent(d):
    e=d['episodes'];f=d['fused'];s=d['stats']
    assert len(e)>0 and np.isfinite(e[['start_s','end_s','duration_s']]).all().all()
    assert (e.end_s>=e.start_s).all() and e.start_s.min()>=-1e-6
    assert e.end_s.max()<=f.time_s.max()+.05
    assert np.allclose(e.duration_s,e.end_s-e.start_s)
    assert np.allclose(e.end_s.iloc[:-1],e.start_s.iloc[1:])
    assert np.isclose(e.duration_s.sum(),s.duration_s.sum())
    assert np.isclose(s.share_percent.sum(),100)
    assert s.episode_count.sum()==len(e)
    return f'{len(e)} episodes; sum {e.duration_s.sum():.6f} s'

meta={'timestamp':datetime.now().isoformat(),'platform':platform.platform(),'python':sys.version,'processor':platform.processor(),'logical_cpus':os.cpu_count(),'physical_cpus':psutil.cpu_count(logical=False),'ram_gib':psutil.virtual_memory().total/2**30,'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','streamlit','plotly','reportlab','joblib']},'timing_scope':'perf_counter around analyse_uploads.__wrapped__; streamlit data cache bypassed, model loaded once beforehand; excludes disk read, upload transfer, chart rendering and browser; PDF generation separately timed','source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/stimalyzer/web_app.py',ROOT/'src/stimalyzer/imu_pipeline.py',ROOT/'src/stimalyzer/model_inference.py',ROOT/'src/stimalyzer/pdf_report.py',ROOT/'models/best_classical_stimming.joblib']}}
try:
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:meta['cpu_name']=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
except OSError:pass
t0=time.perf_counter();bundle=web.load_model();meta['initial_model_load_s']=time.perf_counter()-t0;meta['model_class']=type(bundle['model']).__name__
(OUT/'environment.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('MODEL',meta['initial_model_load_s'],flush=True)
first=None
# Ten test korzysta z zapętlonych danych i służy do pomiaru czasu działania.
for minutes in [12,30,60]:
    inputs=[]
    for folder,location in [('LewaReka','wrist'),('Ledzwie','lumbar')]:
        path=SOURCE/folder/f'{minutes}min.csv';data=path.read_bytes();raw=pd.read_csv(io.BytesIO(data));num=raw[REQUIRED_COLUMNS].apply(pd.to_numeric,errors='coerce');ts=num[TIMESTAMP].to_numpy(float);dt=np.diff(ts)/1e6
        quality.append({'minutes':minutes,'sensor':location,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'rows':len(raw),'invalid_rows':int((~np.isfinite(num.to_numpy()).all(axis=1)).sum()),'non_increasing_timestamps':int((dt<=0).sum()),'duration_s':float((ts[-1]-ts[0])/1e6),'rate_hz':float(1/np.median(dt)),'max_interval_s':float(dt.max()),'gaps_over_0_05s':int((dt>.05).sum())})
        inputs.append(data)
    wb,lb=inputs; wz,lz=zipped(wb),zipped(lb)
    for fmt,a,b in [('CSV',wb,lb),('ZIP',wz,lz)]:
        reference=None; reference_frame=None
        for repeat in range(1,4):
            gc.collect()
            # __wrapped__ omija cache Streamlita. Pliki mamy już w pamięci,
            # a model wczytano wcześniej, więc tych czasów nie doliczamy do analizy.
            t0=time.perf_counter();tup=web.analyse_uploads.__wrapped__(a,'wrist.'+fmt.lower(),b,'lumbar.'+fmt.lower(),None);elapsed=time.perf_counter()-t0
            d=result_dict(tup,minutes);detail=consistent(d)
            ep=d['episodes']
            fingerprint=hashlib.sha256(ep.drop(columns=['confidence']).to_csv(index=False,float_format='%.8f').encode()).hexdigest()
            if reference is None:reference=fingerprint;reference_frame=ep.copy()
            pd.testing.assert_frame_equal(ep,reference_frame,check_exact=False,rtol=1e-10,atol=1e-12)
            # PDF mierzymy oddzielnie od analizy danych.
            tpdf=time.perf_counter();pdf=web.build_pdf_report(d,'Test techniczny wydajności aplikacji.');pdf_elapsed=time.perf_counter()-tpdf
            outcsv=ep.copy();outcsv['start_clock']=outcsv.start_s.map(lambda v:web.as_clock(d['start'],v).isoformat());outcsv['end_clock']=outcsv.end_s.map(lambda v:web.as_clock(d['start'],v).isoformat());csvbytes=outcsv.to_csv(index=False).encode('utf-8');restored=pd.read_csv(io.BytesIO(csvbytes));pd.testing.assert_frame_equal(restored, outcsv,check_dtype=False,check_exact=False,rtol=1e-10)
            timings.append({'minutes':minutes,'format':fmt,'repeat':repeat,'analysis_s':elapsed,'pdf_s':pdf_elapsed,'input_total_bytes':len(a)+len(b),'offset_s':d['offset'],'sync_score':d['sync_confidence'],'shared_duration_s':float(d['fused'].time_s.max()),'classified_duration_s':float(ep.duration_s.sum()),'episodes':len(ep),'result_hash':fingerprint,'pdf_bytes':len(pdf),'process_rss_mib_after':psutil.Process().memory_info().rss/2**20})
            (OUT/f'report_{minutes}min_{fmt}.pdf').write_bytes(pdf);(OUT/f'episodes_{minutes}min_{fmt}.csv').write_bytes(csvbytes)
            print(minutes,fmt,repeat,round(elapsed,4),round(pdf_elapsed,4),detail,flush=True);save()
            if minutes==12 and fmt=='CSV' and repeat==1:first=d
        if fmt=='CSV':csv_hash=reference;csv_frame=reference_frame.copy()
        else:
            pd.testing.assert_frame_equal(reference_frame,csv_frame,check_exact=False,rtol=1e-10,atol=1e-12)
            functional.append({'test':f'CSV/ZIP equivalence {minutes} min','status':'PASS','detail':'Identical episodes and classifications in all 3 repetitions'})
    del tup,d,ep,raw,num,ts,inputs,wb,lb,wz,lz;gc.collect();save()

# Dalsze próby sprawdzają obsługę błędnych plików i ręcznego przesunięcia.
wb=first['wrist_csv'];lb=first['lumbar_csv']
check('Missing required column',lambda:expect_error(pd.read_csv(io.BytesIO(wb)).drop(columns=['Gyroscope X (deg/s)']).to_csv(index=False).encode(),'bad.csv','Brakuje kolumn'))
check('Invalid ZIP',lambda:expect_error(b'not zip','bad.zip','uszkodzony'))
b=io.BytesIO()
with zipfile.ZipFile(b,'w') as z:z.writestr('other.csv','a,b\n1,2')
check('ZIP missing required member',lambda:expect_error(b.getvalue(),'other.zip','nie znaleziono'))
check('Unsupported extension',lambda:expect_error(wb,'input.txt','Obsługiwane'))
def too_short():
    short=first['wrist'].iloc[:100][REQUIRED_COLUMNS].to_csv(index=False).encode()
    try:web.analyse_uploads.__wrapped__(short,'w.csv',short,'l.csv',0.)
    except ValueError as exc:
        assert 'krótkie' in str(exc);return str(exc)
    raise AssertionError('No rejection')
check('Recording shorter than 3 seconds',too_short)
def no_overlap():
    try:web.analyse_uploads.__wrapped__(wb,'w.csv',lb,'l.csv',99999.)
    except ValueError as exc:
        assert 'wspólnego zakresu' in str(exc);return str(exc)
    raise AssertionError('No rejection')
check('No shared time range',no_overlap)
def manual():
    r=result_dict(web.analyse_uploads.__wrapped__(wb,'w.csv',lb,'l.csv',2.),12);assert r['offset']==2 and r['sync_confidence'] is None;consistent(r);return 'Manual offset 2 s applied; common axis starts at 0 s'
check('Manual time offset',manual)
def convert_original():
    p=Path('C:/Users/imiet/Desktop/reka.ximu3');f,_,s=read_ximu_upload(p.read_bytes(),p.name);assert len(f)>10;return f'{len(f)} valid rows; {s}'
check('Original .ximu3 conversion',convert_original)
import pickle

# Ten zapis jest potrzebny skryptowi check_interface_7_3.py.
with (OUT/'first_result.pkl').open('wb') as fh:pickle.dump(first,fh)
save();print('DONE',flush=True)
