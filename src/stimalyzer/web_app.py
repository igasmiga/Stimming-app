"""Stimalyzer — badawczy prototyp analizy ruchu z dwóch czujników x-IMU3."""
from __future__ import annotations

import base64
from datetime import datetime, time, timedelta
from pathlib import Path
import re
import unicodedata

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"

from .imu_pipeline import ACC_COLUMNS, GYRO_COLUMNS, estimate_lumbar_offset_s, fuse_sensor_features
from .model_inference import REPETITIVE_LABELS, activity_statistics, display_label, prediction_episodes, predict_windows
from .pdf_report import build_pdf_report
from .ximu_import import read_ximu_upload

st.set_page_config(page_title="Stimalyzer | Analiza ruchu", page_icon="◌", layout="wide")

COLORS = {"background":"#D7E1EA", "neutral":"#AFC4D4", "uncertain":"#8195A8", "hand_flapping":"#7CC7E8", "x_flapping":"#7CC7E8", "rocking":"#B995DD", "clapping":"#EFB47A", "spinning":"#E69BB8", "walking":"#76C9A4", "toe_walking":"#72BFB7"}
# Nowe adnotacje używają nazw klas modelu. Starsze x_flapping pozostaje
# obsługiwane przy wyświetlaniu wyników, ale nie jest osobną opcją formularza.
ANNOTATION_LABELS = ["background", "neutral", "hand_flapping", "rocking", "walking", "toe_walking", "spinning", "clapping"]

def load_css():
    path = ASSETS / "style.css"
    if path.exists(): st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

def logo_data_uri():
    logo_path = ASSETS / "logo.png"
    if not logo_path.exists(): return ""
    return "data:image/png;base64," + base64.b64encode(logo_path.read_bytes()).decode("ascii")

@st.cache_resource
def load_model():
    """Wczytuje zapisany pakiet; pamięć podręczna zapobiega ponownemu odczytowi."""
    # Aplikacja korzysta z wybranego modelu zapisanego po treningu.
    path = ROOT / "models" / "best_classical_stimming.joblib"
    if path.exists():
        return joblib.load(path)
    raise FileNotFoundError("Brak wytrenowanego modelu w katalogu models/. Uruchom najpierw notebook treningowy.")

@st.cache_data(show_spinner=False)
def analyse_uploads(wrist_bytes, wrist_name, lumbar_bytes, lumbar_name, manual_offset_s):
    """Importuje dwa zapisy, dopasowuje czas i oblicza epizody gotowym modelem."""
    wrist, wrist_csv, wrist_source = read_ximu_upload(wrist_bytes, wrist_name)
    lumbar, lumbar_csv, lumbar_source = read_ximu_upload(lumbar_bytes, lumbar_name)
    # Ręczne przesunięcie pomija szacowanie korelacją.
    if manual_offset_s is None:
        lumbar_offset_s, sync_confidence = estimate_lumbar_offset_s(wrist, lumbar)
        sync_method = "automatyczna synchronizacja ruchu"
    else:
        lumbar_offset_s, sync_confidence = float(manual_offset_s), None
        sync_method = "ręcznie wpisane przesunięcie"
    # Najpierw wspólna oś i sygnały, potem klasy okien oraz epizody.
    fused = fuse_sensor_features(wrist, lumbar, lumbar_time_offset_s=lumbar_offset_s)
    windows = predict_windows(fused, load_model())
    episodes = prediction_episodes(windows)
    return wrist, lumbar, fused, episodes, activity_statistics(episodes), lumbar_offset_s, sync_confidence, sync_method, wrist_csv, lumbar_csv, wrist_source, lumbar_source

def seconds_text(value):
    value = max(0, round(float(value)))
    return f"{value // 60} min {value % 60:02d} s" if value >= 60 else f"{value} s"

def report_filename(participant_id, extension):
    # Usuwamy z identyfikatora znaki, które mogłyby przeszkadzać w nazwie pliku.
    normalized = unicodedata.normalize("NFKD", str(participant_id)).encode("ascii", "ignore").decode("ascii")
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", normalized).strip("-") or "osoba"
    return f"raport_stimalyzer_{safe_id}.{extension}"

def as_clock(start, seconds): return start + timedelta(seconds=float(seconds))

def timeline(episodes, start):
    view = episodes.copy()
    view["początek"] = view.start_s.map(lambda x: as_clock(start, x))
    view["koniec"] = view.end_s.map(lambda x: as_clock(start, x))
    view["Aktywność"] = view.display_label
    view["Czas trwania"] = view.duration_s.map(seconds_text)
    view["Pewność modelu"] = view.confidence.map(lambda x: f"{x:.0%}")
    fig = px.timeline(view, x_start="początek", x_end="koniec", y="Aktywność", color="label", color_discrete_map=COLORS, hover_data={"label":False,"start_s":False,"end_s":False,"duration_s":False,"confidence":False,"Czas trwania":True,"Pewność modelu":True})
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Godzina", tickformat="%H:%M", showgrid=True, gridcolor="#E2E8F0")
    return fig.update_layout(height=410, legend_title_text="Klasa", margin=dict(l=0,r=0,t=20,b=0), plot_bgcolor="white", paper_bgcolor="white")

def chart(stats):
    view = stats[~stats.label.isin(["background", "neutral", "uncertain"])].copy()
    if view.empty: return go.Figure().update_layout(annotations=[dict(text="Brak aktywności do pokazania.", showarrow=False)])
    view["czas"] = view.duration_s.map(seconds_text)
    fig = px.bar(view.sort_values("duration_s"), x="duration_s", y="display_label", orientation="h", color="label", color_discrete_map=COLORS, text="czas", labels={"duration_s":"czas [s]", "display_label":""})
    return fig.update_layout(showlegend=False,height=320,margin=dict(l=0,r=0,t=10,b=0),plot_bgcolor="white",paper_bgcolor="white")

def pie_chart(total, repetitive_time):
    values=[repetitive_time,max(0,total-repetitive_time)]
    fig=px.pie(names=["Ruchy powtarzalne wskazane przez model","Pozostały czas zapisu"],values=values,hole=.58,color_discrete_sequence=["#A78BFA","#D7E1EA"])
    fig.update_traces(textinfo="percent+label",textposition="outside",hovertemplate="%{label}<br>%{value:.1f} s (%{percent})<extra></extra>")
    return fig.update_layout(height=320,showlegend=False,margin=dict(l=0,r=0,t=10,b=0),paper_bgcolor="white",annotations=[dict(text=f"{(100*repetitive_time/total if total else 0):.1f}%<br><span style='font-size:11px'>ruchów<br>powtarzalnych</span>",x=.5,y=.5,font_size=18,showarrow=False)])

def admin(result):
    """Udostępnia podgląd wspólnej osi oraz ręczną edycję i eksport adnotacji."""
    st.header("Panel administratora")
    st.caption("Przebiegi obu czujników, ręczna synchronizacja i etykietowanie danych treningowych. Ten widok techniczny nie jest częścią raportu dla użytkownika.")
    if not result:
        st.info("Najpierw wykonaj analizę dnia. Ta sama sesja pojawi się tutaj do oznaczenia.")
        return
    fused, wrist, lumbar = result["fused"], result["wrist"].copy(), result["lumbar"].copy()

    # Domyślnie pokazujemy synchronizację używaną przez model. Administrator może
    # następnie wskazać w obu plikach ten sam moment, który ma stać się początkiem.
    shared_start = float(fused.attrs.get("shared_start_s", 0.0))
    auto_wrist_start = shared_start
    auto_lumbar_start = shared_start - float(result["offset"])
    sync_session_key = f"{result['session_id']}|{result['offset']:.6f}"
    if st.session_state.get("admin_sync_session") != sync_session_key:
        st.session_state.admin_sync_session = sync_session_key
        st.session_state.admin_wrist_start = auto_wrist_start
        st.session_state.admin_lumbar_start = auto_lumbar_start
        st.session_state.pop("admin_time_range", None)

    st.subheader("1. Ustaw początek i zsynchronizuj czujniki")
    st.caption("Wskaż w obu nagraniach ten sam charakterystyczny moment (np. klaśnięcie lub potrząśnięcie). Oba wskazane punkty staną się chwilą 0 s wspólnej osi.")
    sync_left, sync_right, sync_reset = st.columns([1, 1, 0.8], vertical_alignment="bottom")
    sync_left.number_input(
        "Początek w nagraniu nadgarstka [s]",
        min_value=float(wrist.time_s.min()),
        max_value=float(wrist.time_s.max()),
        step=0.1,
        key="admin_wrist_start",
    )
    sync_right.number_input(
        "Początek w nagraniu lędźwi [s]",
        min_value=float(lumbar.time_s.min()),
        max_value=float(lumbar.time_s.max()),
        step=0.1,
        key="admin_lumbar_start",
    )
    def reset_admin_sync():
        st.session_state.admin_wrist_start = auto_wrist_start
        st.session_state.admin_lumbar_start = auto_lumbar_start
        st.session_state.pop("admin_time_range", None)

    sync_reset.button(
        "Przywróć synchronizację modelu",
        use_container_width=True,
        on_click=reset_admin_sync,
    )

    wrist_start = float(st.session_state.admin_wrist_start)
    lumbar_start = float(st.session_state.admin_lumbar_start)
    # Ta korekta zmienia podgląd do etykietowania. Nie przelicza raportu modelu.
    manual_offset = wrist_start - lumbar_start
    wrist["time_s"] = wrist["time_s"] - wrist_start
    lumbar["time_s"] = lumbar["time_s"] - lumbar_start
    duration = min(float(wrist.time_s.max()), float(lumbar.time_s.max()))
    if duration <= 0:
        st.error("Wybrane początki nie pozostawiają wspólnego fragmentu nagrań. Ustaw wcześniejszy punkt w co najmniej jednym pliku.")
        return
    st.info(f"Wspólny początek ustawiony. Wynikowe przesunięcie lędźwi: {manual_offset:+.2f} s • wspólny zakres: {seconds_text(duration)}")

    st.subheader("2. Obejrzyj dane na wspólnej osi")
    max_range = max(1.0, duration)
    current_range = st.session_state.get("admin_time_range")
    if not current_range or current_range[0] < 0 or current_range[1] > max_range or current_range[0] >= current_range[1]:
        st.session_state.admin_time_range = (0.0, min(max_range, 90.0))
    start_s, end_s = st.slider(
        "Zakres czasu wspólnej osi [s]",
        0.0,
        max_range,
        step=0.5,
        key="admin_time_range",
    )
    for name, frame in [("Nadgarstek", wrist), ("Lędźwie", lumbar)]:
        st.markdown(f"#### {name}")
        view = frame[(frame.time_s >= start_s) & (frame.time_s <= end_s)]
        c1,c2=st.columns(2)
        with c1:
            fig=go.Figure()
            for axis,col in zip("XYZ", ACC_COLUMNS): fig.add_scattergl(x=view.time_s,y=view[col],name=f"acc {axis}",mode="lines")
            fig.update_layout(height=340,margin=dict(l=10,r=10,t=35,b=10),title="Akcelerometr",xaxis_title="czas [s]",yaxis_title="g",legend=dict(orientation="h",y=1.12))
            fig.update_xaxes(range=[start_s,end_s])
            st.plotly_chart(fig,use_container_width=True,key=f"admin_{name}_accelerometer")
        with c2:
            fig=go.Figure()
            for axis,col in zip("XYZ", GYRO_COLUMNS): fig.add_scattergl(x=view.time_s,y=view[col],name=f"gyro {axis}",mode="lines")
            fig.update_layout(height=340,margin=dict(l=10,r=10,t=35,b=10),title="Żyroskop",xaxis_title="czas [s]",yaxis_title="deg/s",legend=dict(orientation="h",y=1.12))
            fig.update_xaxes(range=[start_s,end_s])
            st.plotly_chart(fig,use_container_width=True,key=f"admin_{name}_gyroscope")
    st.subheader("3. Dodaj etykietę")
    with st.form("annotation_form",clear_on_submit=True):
        a,b,c,d=st.columns([1,1,1.5,2])
        label_start=a.number_input("Początek [s]",0.0,duration,float(start_s),0.1)
        label_end=b.number_input("Koniec [s]",0.0,duration,float(end_s),0.1)
        label=c.selectbox("Czynność",ANNOTATION_LABELS,format_func=display_label)
        comment=d.text_input("Komentarz (opcjonalnie)")
        added=st.form_submit_button("Dodaj etykietę")
    if added:
        if label_end <= label_start: st.error("Koniec musi być później niż początek.")
        else:
            st.session_state.setdefault("annotations",[]).append({"start_s":round(label_start,2),"end_s":round(label_end,2),"label":label,"comment":comment})
            st.success("Etykieta dodana.")
    table=pd.DataFrame(st.session_state.get("annotations",[]),columns=["start_s","end_s","label","comment"])
    # Edytor pozwala poprawiać i usuwać wiersze. Po edycji trzeba samodzielnie
    # sprawdzić granice i nakładanie przedziałów; nie ma tu pełnej walidacji.
    if not table.empty:
        edited=st.data_editor(table.sort_values("start_s"),num_rows="dynamic",use_container_width=True,key="annotation_editor")
        st.session_state.annotations=edited.sort_values("start_s").to_dict("records")
        export=edited.copy(); export.insert(0,"session_id",result["session_id"]); export.insert(0,"participant_id",result["participant_id"]); export.insert(2,"annotator","admin"); export["lumbar_offset_s"] = round(manual_offset, 2)
        st.download_button("Pobierz annotations.csv",export.to_csv(index=False).encode("utf-8"),"annotations.csv","text/csv")
    else: st.info("Dodaj pierwszy przedział. Zawsze etykietuj według wspólnej osi czasu.")

def dashboard():
    """Buduje formularz importu i raport; obliczenia wykonuje lokalny Python."""
    logo = logo_data_uri()
    st.markdown(f"<div class='hero'><div><p class='eyebrow'>PROTOTYP BADAWCZY • DWA CZUJNIKI x-IMU3</p><h1>Stimalyzer</h1><p>Przejrzysta analiza dobowego zapisu ruchu z nadgarstka i odcinka lędźwiowego.</p></div><div class='hero-logo-wrap'><img class='hero-logo' src='{logo}' alt='Logo Stimalyzer'></div></div>",unsafe_allow_html=True)
    st.markdown("<div class='classification-note'>Wynik jest klasyfikacją ruchu przez model eksperymentalny. Nie służy do diagnozy autyzmu ani do podejmowania samodzielnych decyzji klinicznych.</div>",unsafe_allow_html=True)
    st.subheader("Wgraj zapis z dnia")
    with st.form("analysis_form"):
        c1,c2,c3=st.columns([1,1,1.2]); day=c1.date_input("Data pomiaru"); clock=c2.time_input("Godzina rozpoczęcia wspólnego pomiaru",value=time(8,0)); participant=c3.text_input("Identyfikator osoby (opcjonalnie)",placeholder="np. DZ-01")
        st.caption("Podaj rzeczywistą godzinę rozpoczęcia zsynchronizowanej osi. Pliki x-IMU3 zapisują czas od uruchomienia czujnika, więc same nie zawierają godziny zegarowej.")
        left,right=st.columns(2); wrist_file=left.file_uploader("Nadgarstek — .ximu3, ZIP lub Inertial.csv",type=["ximu3","zip","csv"]); lumbar_file=right.file_uploader("Lędźwie — .ximu3, ZIP lub Inertial.csv",type=["ximu3","zip","csv"])
        st.caption("Dla pliku .ximu3 aplikacja automatycznie konwertuje nagranie i używa wyłącznie Inertial.csv (akcelerometr + żyroskop).")
        with st.expander("Zaawansowane: ręczna korekta synchronizacji"):
            manual_sync=st.checkbox("Zamiast automatyki użyj własnego przesunięcia",value=False)
            manual_offset=st.number_input("Przesunięcie lędźwi [s]",value=0.0,step=0.1,help="Wpisz: czas tego samego ruchu na nadgarstku − czas tego ruchu na lędźwiach.")
            st.caption("Domyślnie nie wpisujesz nic: aplikacja dopasowuje wspólne fragmenty ruchu na obu czujnikach. Ręczną wartość stosuj tylko, gdy automatyczne dopasowanie jest wyraźnie błędne.")
        submitted=st.form_submit_button("Analizuj zapis",type="primary",use_container_width=True)
    # Analizę uruchamiamy dopiero po wysłaniu całego formularza.
    if submitted:
        if not wrist_file or not lumbar_file: st.error("Wgraj oba pliki — z nadgarstka i z lędźwi.")
        else:
            try:
                with st.spinner("Konwertuję pliki, synchronizuję czujniki i wykonuję predykcję najlepszego modelu…"):
                    wrist,lumbar,fused,episodes,stats,offset,sync_confidence,sync_method,wrist_csv,lumbar_csv,wrist_source,lumbar_source=analyse_uploads(wrist_file.getvalue(),wrist_file.name,lumbar_file.getvalue(),lumbar_file.name,float(manual_offset) if manual_sync else None)
                st.session_state.analysis={"wrist":wrist,"lumbar":lumbar,"fused":fused,"episodes":episodes,"stats":stats,"start":datetime.combine(day,clock),"participant_id":participant or "nie podano","session_id":f"{participant or 'sesja'}-{day.isoformat()}","offset":offset,"sync_confidence":sync_confidence,"sync_method":sync_method,"wrist_csv":wrist_csv,"lumbar_csv":lumbar_csv,"wrist_source":wrist_source,"lumbar_source":lumbar_source}; st.session_state.annotations=[]; st.session_state.observer_note=""
            except Exception as error: st.error(f"Nie udało się przeanalizować plików: {error}")
    result=st.session_state.get("analysis")
    if not result: return
    episodes,stats=result["episodes"],result["stats"]; duration=float(episodes.duration_s.sum()); repetitive=episodes[episodes.is_repetitive]; repetitive_duration=float(repetitive.duration_s.sum())
    st.divider(); st.subheader("Raport z analizy"); sync_text=f"{result['sync_method']} • przesunięcie lędźwi: {result['offset']:+.2f} s"; st.caption(f"Osoba: {result['participant_id']} • wspólny zapis: {seconds_text(duration)} • {sync_text} • model: {load_model().get('model_name', 'Extra Trees')}")
    cards=st.columns(4); cards[0].metric("Czas zapisu",seconds_text(duration)); cards[1].metric("Ruchy powtarzalne",seconds_text(repetitive_duration)); cards[2].metric("Udział ruchów powtarzalnych",f"{(100*repetitive_duration/duration if duration else 0):.1f}%"); cards[3].metric("Epizody ruchów powtarzalnych",len(repetitive))
    left,right=st.columns(2)
    with left: st.markdown("#### Łączny czas według aktywności"); st.plotly_chart(chart(stats),use_container_width=True)
    with right: st.markdown("#### Udział ruchów powtarzalnych w zapisie"); st.plotly_chart(pie_chart(duration,repetitive_duration),use_container_width=True)
    st.markdown("#### Oś dnia"); st.plotly_chart(timeline(episodes,result["start"]),use_container_width=True)
    st.markdown("#### Rozpoznane okresy ruchów powtarzalnych")
    if repetitive.empty: st.info("Model nie wskazał w tym zapisie okresów klasyfikowanych jako ruchy powtarzalne.")
    else:
        table=repetitive.copy(); table["od"]=table.start_s.map(lambda x:as_clock(result["start"],x).strftime("%H:%M:%S")); table["do"]=table.end_s.map(lambda x:as_clock(result["start"],x).strftime("%H:%M:%S")); table["czas"]=table.duration_s.map(seconds_text); table["pewność modelu"]=table.confidence.map(lambda x:f"{x:.0%}")
        st.dataframe(table[["od","do","display_label","czas","pewność modelu"]].rename(columns={"display_label":"aktywność"}),use_container_width=True,hide_index=True)
    st.markdown("#### Notatka obserwatora")
    st.caption("Wpisz kontekst dnia, obserwację opiekuna lub elementy wymagające weryfikacji. Notatka zostanie dołączona do PDF, ale nie zmienia predykcji modelu.")
    # Notatka trafia tylko do raportu PDF i nie wpływa na klasyfikację.
    observer_note=st.text_area("Notatka dotycząca osoby i dnia",placeholder="Np. opiekun zgłaszał trudniejszy dzień w przedszkolu; warto porównać okres 10:30-11:00 z obserwacją.",key="observer_note",height=110,max_chars=500)
    # Godziny liczymy z początku podanego przez użytkownika, nie z zegara czujnika.
    export=episodes.copy(); export["start_clock"]=export.start_s.map(lambda x:as_clock(result["start"],x).isoformat()); export["end_clock"]=export.end_s.map(lambda x:as_clock(result["start"],x).isoformat())
    csv_name=report_filename(result["participant_id"],"csv"); pdf_name=report_filename(result["participant_id"],"pdf")
    c1,c2=st.columns(2); c1.download_button("Pobierz raport CSV",export.to_csv(index=False).encode("utf-8"),csv_name,"text/csv"); c2.download_button("Pobierz raport PDF",build_pdf_report(result,observer_note),pdf_name,"application/pdf",type="primary")
    with st.expander("Pliki użyte do analizy"):
        st.caption(f"Nadgarstek: {result['wrist_source']} • Lędźwie: {result['lumbar_source']}")
        c1,c2=st.columns(2); c1.download_button("Pobierz Inertial.csv z nadgarstka",result["wrist_csv"],"wrist_Inertial.csv","text/csv"); c2.download_button("Pobierz Inertial.csv z lędźwi",result["lumbar_csv"],"lumbar_Inertial.csv","text/csv")

def main():
    load_css(); st.session_state.setdefault("admin_mode",False)
    with st.sidebar:
        st.markdown("## Stimalyzer"); st.caption("Analiza ruchu • x-IMU3")
        if st.button("← Wróć do analizy" if st.session_state.admin_mode else "Panel administratora",use_container_width=True): st.session_state.admin_mode=not st.session_state.admin_mode; st.rerun()
        st.caption("Tutaj można zobaczyć przebiegi czujników, zsynchronizować nagrania i samodzielnie etykietować dane.")
    admin(st.session_state.get("analysis",{})) if st.session_state.admin_mode else dashboard()

if __name__ == "__main__": main()
