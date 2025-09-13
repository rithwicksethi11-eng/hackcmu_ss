import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime, timedelta, time, date
import heapq
from collections import defaultdict
import joblib
from ics import Calendar, Event
from zoneinfo import ZoneInfo  # Python 3.9+

st.set_page_config(page_title="Student Scheduler", layout="wide")

st.title("📅 Student Scheduler (AI Powered)")
st.markdown("Fill in your skill levels to generate a personalized weekly/monthly schedule. Hours are predicted by an ML model.")

# -----------------------------
# Load ML model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("study_hours_model.pkl")

model = load_model()

# -----------------------------
# Free Time Settings
# -----------------------------
MAX_FREE_HOURS_PER_DAY = 2  # cap for free time
MAX_STREAK = 3              # max continuous work hours before fatigue kicks in

# -----------------------------
# Input: Subjects + Classes
# -----------------------------
st.header("Class Schedule")
num_subjects = st.number_input("How many subjects?", 1, 15, 3)
subjects = []

for i in range(num_subjects):
    subj = st.text_input(f"Subject {i+1} - Name")

    # Skill inputs
    math_skill = st.slider(f"Math skill for {subj}", 0, 10, 5, key=f"math_{i}")
    prog_skill = st.slider(f"Programming skill for {subj}", 0, 10, 5, key=f"prog_{i}")
    sys_skill  = st.slider(f"Systems skill for {subj}", 0, 10, 5, key=f"sys_{i}")
    ai_skill   = st.slider(f"AI/ML skill for {subj}", 0, 10, 5, key=f"ai_{i}")
    rob_skill  = st.slider(f"Robotics skill for {subj}", 0, 10, 5, key=f"rob_{i}")
    res_skill  = st.slider(f"Research skill for {subj}", 0, 10, 5, key=f"res_{i}")

    row = {
        "Math": math_skill,
        "Programming": prog_skill,
        "Systems": sys_skill,
        "AI/ML": ai_skill,
        "Robotics": rob_skill,
        "Research": res_skill,
        "Recommended_Hrs": 10,
        "# Responses": 50,
        "Response Rate": 0.8,
        "Interest in student learning": 4,
        "Clearly explain course requirements": 4,
        "Clear learning objectives & goals": 4,
        "Instructor provides feedback to students to improve": 4,
        "Demonstrate importance of subject matter": 4,
        "Explains subject matter of course": 4,
        "Show respect for all students": 5,
        "Overall teaching rate": 4,
        "Overall course rate": 4,
    }

    X_input = pd.DataFrame([row])[model.feature_names_in_]
    hours_alloc = round(model.predict(X_input)[0], 1)
    st.markdown(f"**Predicted weekly hours for {subj}: {hours_alloc} hrs**")

    st.markdown(f"**Class Times for {subj}**")
    num_class_days = st.number_input(f"How many class days for {subj}?", 1, 7, 2, key=f"cnum_{i}")
    subj_classes = []
    for j in range(num_class_days):
        col1, col2, col3 = st.columns(3)
        with col1:
            day = st.selectbox(f"Day {j+1}", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], key=f"cday_{i}_{j}")
        with col2:
            start_time = st.time_input(f"Start time {j+1}", value=time(9,0), key=f"cst_{i}_{j}")
        with col3:
            duration = st.number_input(f"Duration (hrs) {j+1}", 0.5, 6.0, 1.0, 0.5, key=f"cdur_{i}_{j}")
        subj_classes.append({"Day": day, "Start": start_time, "Duration": duration})

    subjects.append({"Subject": subj, "Hours": hours_alloc, "Classes": subj_classes})

# -----------------------------
# Fixed Events
# -----------------------------
st.header("Weekly Fixed Events (Labs, Seminars, Meetings)")
num_events = st.number_input("How many fixed events?", 0, 20, 2)
events = []
for i in range(num_events):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        ev = st.text_input(f"Event {i+1} - Name", key=f"evn_{i}")
    with col2:
        day = st.selectbox(f"Event {i+1} - Day", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], key=f"eday_{i}")
    with col3:
        start_time = st.time_input(f"Event {i+1} - Start", value=time(14,0), key=f"etime_{i}")
    with col4:
        duration = st.number_input(f"Duration (hrs)", 0.5, 6.0, 2.0, 0.5, key=f"edur_{i}")
    events.append({"Event": ev, "Day": day, "Start": start_time, "Duration": duration})

# -----------------------------
# Tasks
# -----------------------------
st.header("Deadlines (Assignments, Exams, Projects)")
num_tasks = st.number_input("How many tasks?", 0, 20, 3)
tasks = []
for i in range(num_tasks):
    col1, col2, col3 = st.columns(3)
    with col1:
        task = st.text_input(f"Task {i+1} - Name", key=f"tname_{i}")
    with col2:
        subj = st.selectbox(f"Task {i+1} - Subject", [s["Subject"] for s in subjects], key=f"tsub_{i}")
    with col3:
        deadline = st.date_input(f"Deadline {i+1}", value=date.today()+timedelta(days=7), key=f"tdead_{i}")
    if task:
        tasks.append({"name": task, "subject": subj, "deadline": datetime.combine(deadline, time(23,59))})

# -----------------------------
# Preferences
# -----------------------------
st.header("Preferences")
sleep_start = st.time_input("Sleep start time", value=time(23,0))
sleep_end = st.time_input("Wake up time", value=time(7,0))
lunch_time = st.time_input("Lunch time", value=time(13,0))

# -----------------------------
# Scheduler Helpers
# -----------------------------
days_of_week = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
today = datetime.today()

def compute_priority(task, subj_map):
    subj = task["subject"]
    remaining = subj_map[subj]["Remaining"]
    time_left = max((task["deadline"] - datetime.now()).days, 1)
    return remaining / time_left

def daily_schedule(day, tasks, fixed_blocks, subj_map, base_date):
    schedule = {}
    for h in range(sleep_end.hour, sleep_start.hour):
        schedule[h] = None

    if lunch_time.hour in schedule:
        schedule[lunch_time.hour] = "Lunch"

    if day in fixed_blocks:
        for block in fixed_blocks[day]:
            for dh in range(int(block["Start"].hour), int(block["Start"].hour + block["Duration"])):
                if dh in schedule:
                    schedule[dh] = block["Name"]

    counter, free_time_used, work_streak = 0, 0, 0
    assigned_today = defaultdict(int)

    for h in schedule:
        if schedule[h] is None:
            pq = []
            for t in tasks:
                subj = t["subject"]
                if subj_map[subj]["Remaining"] > 0:
                    pr = compute_priority(t, subj_map)
                    pq.append((-pr, counter, {"name": t["name"], "subject": subj}))
                    counter += 1

            # Free time insertion
            if free_time_used < MAX_FREE_HOURS_PER_DAY:
                fatigue_boost = 1.0 + 0.3 * max(0, work_streak - MAX_STREAK)
                free_priority = 0.4 * fatigue_boost
                pq.append((-free_priority, counter, {"name": "Free Time"}))
                counter += 1

            if not pq:
                continue

            heapq.heapify(pq)
            _, _, chosen_task = heapq.heappop(pq)

            if chosen_task["name"] == "Free Time":
                schedule[h] = "Free Time"
                free_time_used += 1
                work_streak = 0
            else:
                schedule[h] = f"{chosen_task['name']} ({chosen_task['subject']})"
                subj_map[chosen_task["subject"]]["Remaining"] -= 1
                work_streak += 1
                assigned_today[chosen_task["name"]] += 1

    return schedule

# -----------------------------
# Export to ICS (Monthly, EST)
# -----------------------------
def export_monthly_to_ics(weekly_plans, start_date, tz="America/New_York"):
    c = Calendar()
    tzinfo = ZoneInfo(tz)

    for w, weekly_plan in enumerate(weekly_plans):
        base_date = start_date + timedelta(weeks=w)
        for i, day in enumerate(days_of_week):
            current_date = base_date + timedelta(days=i)
            for hour, task in weekly_plan[day].items():
                if task:
                    e = Event()
                    e.name = task
                    e.begin = datetime.combine(current_date.date(), time(hour=hour, tzinfo=tzinfo))
                    e.end = e.begin + timedelta(hours=1)
                    c.events.add(e)
    return str(c)

# -----------------------------
# Render Graphs
# -----------------------------
def render_weekly(weekly_plan):
    df = pd.DataFrame([
        {"Day": day, "Hour": h, "Task": task}
        for day, slots in weekly_plan.items()
        for h, task in slots.items()
    ])
    fig = px.scatter(df, x="Day", y="Hour", color="Task", symbol="Task")
    fig.update_yaxes(title="Hour of Day", autorange="reversed")
    st.subheader("📆 Weekly Layout")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Run button
# -----------------------------
if st.button("Generate Schedule"):
    subj_map = {s["Subject"]: {"Remaining": s["Hours"]} for s in subjects}
    fixed_blocks = defaultdict(list)
    for s in subjects:
        for c in s["Classes"]:
            fixed_blocks[c["Day"]].append({"Name": s["Subject"], "Start": c["Start"], "Duration": c["Duration"]})
            subj_map[s["Subject"]]["Remaining"] -= c["Duration"]
    for e in events:
        fixed_blocks[e["Day"]].append({"Name": e["Event"], "Start": e["Start"], "Duration": e["Duration"]})

    # Generate 4 weeks of plans
    weekly_plans = []
    for w in range(4):
        wp = {day: daily_schedule(day, tasks.copy(), fixed_blocks, subj_map.copy(), today+timedelta(weeks=w)) for day in days_of_week}
        weekly_plans.append(wp)

    # Render first week view
    render_weekly(weekly_plans[0])

    # Export full month ICS
    ics_content = export_monthly_to_ics(weekly_plans, today, tz="America/New_York")
    st.download_button("📥 Download Monthly Schedule (ICS)", 
                       data=ics_content, 
                       file_name="monthly_schedule.ics", 
                       mime="text/calendar")
