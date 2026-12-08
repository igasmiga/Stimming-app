"""Sprawdza widoki aplikacji za pomocą Streamlit AppTest."""
from pathlib import Path
import argparse,pickle,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from streamlit.testing.v1 import AppTest
parser=argparse.ArgumentParser()
parser.add_argument('--output-dir',type=Path,default=ROOT/'reports/chapter_7_3')
args=parser.parse_args()
OUT=args.output_dir
OUT.mkdir(parents=True,exist_ok=True)
# Korzystamy z wyniku wcześniejszej analizy, żeby testować sam interfejs.
with (ROOT/'reports/chapter_7_3/first_result.pkl').open('rb') as fh:result=pickle.load(fh)
tests=[]
def run(name,fn):
    try:detail=fn();tests.append({'test':name,'status':'PASS','detail':str(detail)})
    except Exception as exc:tests.append({'test':name,'status':'FAIL','detail':repr(exc)})
    (OUT/'interface_tests.json').write_text(json.dumps(tests,ensure_ascii=False,indent=2),encoding='utf-8')
    print(tests[-1],flush=True)
def button(app,label):return next(x for x in app.button if x.label==label)
def number(app,label):return next(x for x in app.number_input if x.label==label)
# AppTest uruchamia widoki Streamlita, ale nie zastępuje testu w przeglądarce.
at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
def missing():
    button(at,'Analizuj zapis').click().run()
    assert not list(at.exception)
    assert any('Wgraj oba pliki' in e.value for e in at.error)
    return 'Displayed request to upload both files'
run('Interface: no files submitted',missing)
at.session_state.analysis=result
at.session_state.annotations=[]
at.session_state.observer_note='Kontrola interfejsu'
at.run()
def dashboard():
    assert not list(at.exception),[str(e) for e in at.exception]
    assert len(at.metric)==4
    assert len(at.get('plotly_chart'))==3
    assert len(at.get('download_button'))==4
    return '4 summary cards, 3 charts, 4 download controls; no exceptions'
run('Interface: display computed report',dashboard)
button(at,'Panel administratora').click().run()

# Formularz ma zapisać techniczną nazwę klasy, czyli hand_flapping.
def annotation():
    activity=next(x for x in at.selectbox if x.label=='Czynność')
    assert len(activity.options)==len(set(activity.options)),repr(activity.options)
    assert activity.options.count('machanie rękami')==1,repr(activity.options)
    number(at,'Początek [s]').set_value(0.)
    number(at,'Koniec [s]').set_value(10.)
    activity.select('hand_flapping')
    button(at,'Dodaj etykietę').click().run()
    assert not list(at.exception),[str(e) for e in at.exception]
    assert len(at.session_state.annotations)==1,repr(at.session_state.annotations)
    assert at.session_state.annotations[0]['label']=='hand_flapping',repr(at.session_state.annotations)
    return 'Annotation 0-10 s added; export control present'
run('Interface: add annotation',annotation)
def invalid_annotation():
    number(at,'Początek [s]').set_value(10.)
    number(at,'Koniec [s]').set_value(5.)
    button(at,'Dodaj etykietę').click().run()
    assert not list(at.exception)
    assert any('Koniec musi być później' in e.value for e in at.error)
    assert len(at.session_state.annotations)==1
    return 'Invalid interval rejected; annotation count unchanged'
run('Interface: end before start',invalid_annotation)
def unique_annotation():
    number(at,'Początek [s]').set_value(12.)
    number(at,'Koniec [s]').set_value(20.)
    next(x for x in at.selectbox if x.label=='Czynność').select('rocking')
    button(at,'Dodaj etykietę').click().run()
    assert not list(at.exception)
    assert len(at.session_state.annotations)==2,repr(at.session_state.annotations)
    assert at.session_state.annotations[-1]['label']=='rocking',repr(at.session_state.annotations)
    return 'Unique display label rocking correctly saved for 12-20 s'
run('Interface: add annotation with unique label',unique_annotation)
def preview_sync():
    number(at,'Początek w nagraniu nadgarstka [s]').set_value(0.)
    number(at,'Początek w nagraniu lędźwi [s]').set_value(2.)
    at.run()
    assert not list(at.exception)
    assert any('-2.00 s' in e.value for e in at.info)
    assert at.session_state.analysis['offset']==result['offset']
    return 'Preview offset changed to -2 s; model result retained (admin preview only)'
run('Interface: adjust admin preview synchronization',preview_sync)
# Edycję komórek sprawdzano osobno w przeglądarce; ten skrypt jej nie odtwarza.
tests.append({'test':'Interface: edit/delete annotation via data editor','status':'NOT_TESTED','detail':'AppTest does not emulate cell editing here'})
(OUT/'interface_tests.json').write_text(json.dumps(tests,ensure_ascii=False,indent=2),encoding='utf-8')
