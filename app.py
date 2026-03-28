import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from streamlit_option_menu import option_menu

# ------------------ LOAD MODEL ------------------
ensemble_model = joblib.load("model/ensembleML_health_model.pkl")
health_scaler = joblib.load("model/health_scaler.pkl")
ann_model = load_model("model/ann_weather_model.keras")
weather_scaler = joblib.load("model/weather_scaler.pkl")

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Intelligent System Project", layout="wide")

st.markdown("""
<style>
    @import url(
        'https://fonts.googleapis.com/css2?'
        'family=Sarabun:wght@300;400;700&display=swap'
    );

    /* 1. เปลี่ยนพื้นหลังทั้งหน้าเว็บให้มี Gradient อ่อนๆ */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        background-attachment: fixed;
    }

    /* 2. ปรับแต่ง Card ให้ดูเด่นออกมาจากพื้นหลัง */
    .stCard {
        background: rgba(255, 255, 255, 0.9);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.5);
        text-align: center;
        transition: all 0.3s ease;
    }

    .stCard:hover {
        transform: translateY(-8px);
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.12);
    }

    /* 3. หัวข้อหลัก */
    .main-title {
        color: #2c3e50;
        font-weight: 800;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.05);
    }

    /* 4. ปรับแต่งปุ่มให้ดูแพง */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        color: white !important;
        border: none;
        padding: 0.7rem;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(75, 108, 183, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# ------------------ INPUT ------------------
def get_health_input():
    st.subheader("🩺 Health Information")
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("อายุ (Age)", 0, 100, 25)
        stress_level = st.slider("ระดับความเครียด (Stress Level)", 1, 10, 5)
        exercise_level = st.slider(
            "ระดับการออกกำลังกาย (Exercise Level)", 0, 5, 3
        )
        sleep_hours = st.number_input(
            "จำนวนชั่วโมงการนอน (Sleep Hours)", 0.0, 12.0, 7.0
        )
        bmi = st.number_input("BMI (kg/m²)", 10.0, 40.0, 22.0)
        blood_pressure = st.number_input(
            "ความดันโลหิต (Blood Pressure)", 60, 200, 120
        )
        cholesterol = st.number_input(
            "ค่าคอเลสเตอรอลรวม (Cholesterol)", 100, 300, 180
        )

    with col2:
        glucose = st.number_input("ระดับน้ำตาลในเลือด (Glucose)", 50, 200, 100)
        heart_rate = st.number_input(
            "อัตราการเต้นของหัวใจ (Heart Rate)", 50, 150, 80
        )
        gender = st.selectbox(
            "เพศ (Gender)",
            [0, 1],
            format_func=lambda x: "Female" if x == 1 else "Male",
        )
        smoking = st.selectbox(
            "การสูบบุหรี่ (Smoking)",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        alcohol = st.selectbox(
            "การดื่มเหล้า (Alcohol)",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        diet = st.selectbox(
            "คุณภาพการรับประทานอาหาร (Diet Quality)",
            [0, 1, 2],
            format_func=lambda x: ["Low", "Medium", "High"][x],
        )
        family_history = st.selectbox(
            "ประวัติครอบครัว (Family History)",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    symptoms = st.multiselect(
        "อาการ (Symptoms)",
        ["มีไข้ (Fever)", "ไอ (Cough)", "เหนื่อยล้า (Fatigue)"]
    )
    symptom_fever = 1 if "มีไข้ (Fever)" in symptoms else 0
    symptom_cough = 1 if "ไอ (Cough)" in symptoms else 0
    symptom_fatigue = 1 if "เหนื่อยล้า (Fatigue)" in symptoms else 0
    region = st.selectbox(
        "พื้นที่ที่อาศัย (Region)",
        ["ชนบท (Rural)", "ชานเมือง (Suburban)", "เมือง (Urban)"]
    )
    region_rural = 1 if region == "ชนบท (Rural)" else 0
    region_suburban = 1 if region == "ชานเมือง (Suburban)" else 0
    region_urban = 1 if region == "เมือง (Urban)" else 0

    return np.array(
        [
            [
                age,
                gender,
                bmi,
                blood_pressure,
                cholesterol,
                glucose,
                heart_rate,
                smoking,
                alcohol,
                diet,
                exercise_level,
                family_history,
                stress_level,
                sleep_hours,
                symptom_fever,
                symptom_cough,
                symptom_fatigue,
                region_rural,
                region_suburban,
                region_urban,
            ]
        ]
    )


def get_weather_input():
    st.subheader("🌦️ Weather Information")

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.slider(
            "อุณหภูมิ (Temperature in °C)", -10.0, 50.0, 25.0
        )
        humidity = st.slider(
            "เปอร์เซ็นต์ความชื้น (Humidity in %)", 0.0, 100.0, 60.0
        )
        cloud_cover = st.slider(
            "ปริมาณเมฆปกคลุม (Cloud Cover in %)", 0.0, 100.0, 50.0
        )
        uv_index = st.slider("ดัชนี UV (UV Index)", 0.0, 15.0, 5.0)
        pressure = st.number_input(
            "ความดันอากาศ (Pressure in hPa)", 900.0, 1100.0, 1000.0
        )
        dew_point = st.number_input(
            "จุดน้ำค้าง (Dew Point in °C)", -10.0, 30.0, 20.0
        )

    with col2:
        wind_speed = st.number_input(
            "ความเร็วลม (Wind Speed)", 0.0, 120.0, 10.0
        )
        visibility = st.number_input(
            "ความสามารถในการมองเห็น (Visibility in km)",
            0.0, 15.0, 5.0
        )
        precipitation = st.number_input(
            "ปริมาณน้ำฝน (Precipitation in %)", 0.0, 100.0, 10.0
        )
        weather = st.selectbox(
            "สภาพอากาศ (Weather Condition)",
            ["ปลอดโปร่ง (Clear)", "เมฆมาก (Cloudy)", "พายุ (Storm)"]
        )
        weather_condition_clear = 1 if weather == "ปลอดโปร่ง (Clear)" else 0
        weather_condition_cloudy = 1 if weather == "เมฆมาก (Cloudy)" else 0
        weather_condition_storm = 1 if weather == "มีพายุ (Storm)" else 0
        season = st.selectbox(
            "ฤดูกาล (Season)",
            ["ฤดูฝน (Rainy)", "ฤดูร้อน (Summer)", "ฤดูหนาว (Winter)"]
        )
        season_rainy = 1 if season == "ฤดูฝน (Rainy)" else 0
        season_summer = 1 if season == "ฤดูร้อน (Summer)" else 0
        season_winter = 1 if season == "ฤดูหนาว (Winter)" else 0
        location = st.selectbox(
            "ตำแหน่งในพยากรณ์อากาศ (Location Type)",
            ["ชายฝั่ง (Coastal)", "ภายในประเทศ (Inland)", "ภูเขา (Mountain)"]
        )
        location_type_coastal = 1 if location == "ชายฝั่ง (Coastal)" else 0
        location_type_inland = 1 if location == "ภายในประเทศ (Inland)" else 0
        location_type_mountain = 1 if location == "ภูเขา (Mountain)" else 0

    return np.array([[
        temperature, humidity, wind_speed, pressure, cloud_cover,
        visibility, uv_index, precipitation, dew_point,
        weather_condition_clear, weather_condition_cloudy,
        weather_condition_storm, season_rainy, season_summer, season_winter,
        location_type_coastal, location_type_inland, location_type_mountain
    ]])


# ------------------ SESSION STATE FOR NAVIGATION ------------------
# ตรวจสอบว่ามีคีย์ 'nav_selection' หรือยัง ถ้าไม่มีให้ตั้งเป็น 'Home'
if 'nav_selection' not in st.session_state:
    st.session_state.nav_selection = "Home"


# ฟังก์ชันสำหรับเปลี่ยนหน้า
def change_page(page_name):
    st.session_state.nav_selection = page_name


# ------------------ NAV ------------------
# รายชื่อหน้าทั้งหมด (ต้องเรียงลำดับให้ตรงกับ options)
pages = [
    "Home",
    "ML Model Description",
    "ANN Model Description",
    "Test ML Model",
    "Test ANN Model"
]

with st.sidebar:
    st.markdown(
        "<h2 style='text-align: center;'>"
        "Intelligent System Project</h2>",
        unsafe_allow_html=True
    )
    st.write("---")

    # คำนวณ index จากหน้าที่ถูกเลือกไว้ใน session_state
    current_index = pages.index(st.session_state.nav_selection)
    selected = option_menu(
        menu_title="Navigation",
        options=pages,
        icons=[
            "house-door",
            "journal-code",
            "cpu-fill",
            "heart-pulse",
            "cloud-sun"
        ],
        menu_icon="compass",
        default_index=current_index,  # ใช้ index จาก session_state
        key="main_menu",  # เพิ่ม key ให้กับ menu
        styles={
            "container": {
                "padding": "5!important",
                "background-color": "transparent"
            },
            "nav-link": {
                "font-size": "15px",
                "text-align": "left",
                "margin": "5px",
                "border-radius": "10px"
            },
            "nav-link-selected": {"background-color": "#FF4B4B"},
        }
    )
    # อัปเดต session_state เมื่อมีการคลิกที่เมนู sidebar โดยตรง
    st.session_state.nav_selection = selected
    st.write("---")
    st.caption(
        "Developed by Patsakorn Vichetpun (6704062612341)"
    )

# ------------------ HOME ------------------
if selected == "Home":
    # สร้าง Hero Section แบบกระชับ
    st.markdown("""
        <div style='text-align: center; padding: 0.5rem 0rem;'>
            <h1 class='main-title' style='font-size: 2.5rem;'>
            Intelligent System Project
            </h1>
            <p style='font-size: 1.1rem; color: #666; margin-top: -10px;'>
                Health Risk Prediction & Weather Forecasting
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ใช้ columns โดยไม่ใส่ divider หนาๆ
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class='stCard' style='text-align: center;'>
            <h3 style='margin-bottom: 0.5rem;'>🩺 Health Risk</h3>
            <p style='font-size: 0.9rem; margin-bottom: 0.5rem;'>
            วิเคราะห์ความเสี่ยงสุขภาพด้วย
            </p>
            <p style='color: #FF4B4B; font-weight: bold; font-size: 0.95rem;'>
            Ensemble Machine Learning
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='stCard' style='text-align: center;'>
            <h3 style='margin-bottom: 0.5rem;'>🌧️ Weather Forecast</h3>
            <p style='font-size: 0.9rem; margin-bottom: 0.5rem;'>
            พยากรณ์โอกาสเกิดฝนด้วยระบบ
            </p>
            <p style='color: #FF4B4B; font-weight: bold; font-size: 0.95rem;'>
            Neural Network (ANN)
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Footer แบบชิดขอบล่าง
    st.markdown("<br>", unsafe_allow_html=True)  # เว้นระยะจิดเดียว
    st.caption(
        "🤖 พัฒนาด้วย Python, Streamlit และ Machine Learning Frameworks"
    )

# ------------------ ML PAGE ------------------
elif selected == "ML Model Description":
    st.title("🏥 Machine Learning Model Details")

    # --- Section 1: Overview ---
    st.markdown("### 📋 Project Overview")
    st.info(
        "โมเดลนี้ถูกพัฒนาขึ้นเพื่อวิเคราะห์และทำนายสภาวะสุขภาพ "
        "(**Health Risk Prediction**) โดยใช้เทคนิค "
        "**Ensemble Machine Learning** เพื่อเพิ่มความแม่นยำ"
        "และความเสถียรในการพยากรณ์ว่าผู้ป่วยมีอาการป่วย"
        "หรือไม่"
    )

    # --- Section 2: Dataset Info ---
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📊 Dataset Info")
        st.write(
            "- **ขนาดข้อมูล:** 3,000 Rows × 19 Columns\n"
            "- **ประเภทงาน:** "
            "Binary Classification (Diseased / Healthy)\n"
            "- **แหล่งที่มา:** ChatGPT Generated"
        )
    with col2:
        st.markdown("#### 📈 Model Performance")
        st.metric(label="Initial Accuracy", value="89.14%")
        st.metric(
            label="Final Accuracy (Tuned)",
            value="89.67%",
            delta="0.53%"
        )

    # --- Section 3: Feature Details ---
    with st.expander("🔍 รายละเอียดข้อมูล (Feature Description)"):
        st.markdown("""
        | Feature | Type | Description |
        | :--- | :--- | :--- |
        | **age** | Discrete Numerical | อายุของผู้ป่วย |
        | **gender** | Nominal Categorical | เพศของผู้ป่วย |
        | **bmi** | Continuous Numerical | ดัชนีมวลกาย |
        | **blood_pressure** | Discrete Numerical | ความดันโลหิต |
        | **cholesterol** | Discrete Numerical | ค่าไขมันคอเลสเตอรอล |
        | **glucose** | Discrete Numerical | ระดับน้ำตาลในเลือด |
        | **heart_rate** | Discrete Numerical | อัตราการเต้นของหัวใจ |
        | **smoking** | Nominal Categorical | พฤติกรรมการสูบบุหรี่ |
        | **alcohol** | Nominal Categorical | พฤติกรรมการดื่มสุรา |
        | **diet** | Ordinal Categorical | คุณภาพอาหารที่บริโภค |
        | **exercise_level** | Ordinal Categorical | ระดับการออกกำลังกาย |
        | **stress_level** | Ordinal Categorical | ระดับความเครียด |
        | **sleep_hours** | Continuous Numerical | จำนวนชั่วโมงการนอน |
        | **symptom_fever** | Nominal Categorical | มีอาการไข้หรือไม่ |
        | **symptom_cough** | Nominal Categorical | มีอาการไอหรือไม่ |
        | **symptom_fatigue** | Nominal Categorical | มีอาการเหนื่อยล้าหรือไม่ |
        | **region** | Nominal Categorical | ที่อยู่อาศัย (ชนบท-Rural, ชานเมือง-Suburban, เมือง-Urban) |
        | **disease (Target)** | Nominal Categorical | **สถานะการเจ็บป่วย (ป่วย / ไม่ป่วย)** |
        """)

    # --- Section 4: Development Process ---
    st.markdown("### 🛠️ Development Workflow")
    tab1, tab2, tab3 = st.tabs([
        "1. Data Preprocessing",
        "2. Model Architecture",
        "3. Optimization"
    ])
    with tab1:
        st.markdown(
            "1. **จัดการ Missing Data:** \n"
            "   - Numerical: แทนที่ด้วย **Median** "
            "(เพื่อลดผลกระทบจาก Outlier)\n"
            "   - Categorical: แทนที่ด้วย **Mode**\n"
            "2. **Data Cleaning:** ลบข้อมูลซ้ำ (Duplicates) "
            "และจัดการ Outliers\n"
            "3. **Encoding:** \n"
            "   - ทำ **Ordinal Encoding** สำหรับ Gender และ Diet\n"
            "   - ทำ **One-Hot Encoding** สำหรับ Region\n"
            "4. แบ่งข้อมูลเป็น Train set และ Test set\n"
            "5. ใช้ **SMOTE** เพื่อแก้ปัญหา Data Imbalance\n"
            "6. ใช้ **Standard Scaling** "
            "ปรับช่วงของข้อมูลให้เหมาะสม"
        )
    with tab2:
        st.write("โมเดลใช้เทคนิค **Majority Voting** จาก 5 อัลกอริทึมหลัก:")
        st.code("""
        1. Random Forest Classifier
        2. Support Vector Classifier (SVC)
        3. Logistic Regression
        4. K-Neighbors Classifier
        5. Decision Tree Classifier
        """)
    with tab3:
        st.success("✅ **Hyperparameter Tuning**")
        st.write(
            "มีการทำ Tuning เฉพาะในโมเดล "
            "**Random Forest** และ **SVC** ส่งผลให้ค่า Accuracy \n"
            "เพิ่มขึ้นจาก **89.14%** เป็น **89.67%** "
            "ก่อนจะทำการ Export model เพื่อใช้งานจริง"
        )
    st.markdown('---')

# ------------------ ANN PAGE ------------------
elif selected == "ANN Model Description":
    st.title("🌦️ Artificial Neural Network Model Details")

    # --- Section 1: Overview ---
    st.markdown("### 📋 Project Overview")
    st.info(
        "โมเดลนี้ถูกพัฒนาขึ้นเพื่อพยากรณ์โอกาสการเกิดฝน "
        "(**Rain Prediction**) โดยใช้โครงสร้าง "
        "**Artificial Neural Network (ANN)** แบบ Deep Learning "
        "เพื่อวิเคราะห์ความสัมพันธ์ที่ซับซ้อนของปัจจัย"
        "ทางอุตุนิยมวิทยา"
    )

    # --- Section 2: Dataset Info ---
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📊 Dataset Info")
        st.write(
            "- **ขนาดข้อมูล:** 3,000 Rows × 13 Columns\n"
            "- **ประเภทงาน:** "
            "Binary Classification (Rain / No Rain)\n"
            "- **แหล่งที่มา:** ChatGPT Generated"
        )
    with col2:
        st.markdown("#### 📈 Model Performance")
        st.metric(label="Final Test Accuracy", value="88.94%")
        st.caption(
            "โมเดลมีความแม่นยำสูงในการแยกแยะสภาวะฝนตก"
            "จากข้อมูลบรรยากาศ"
        )

    # --- Section 3: Feature Details ---
    with st.expander("🔍 รายละเอียดข้อมูล (Feature Description)"):
        st.markdown("""
        | Feature | Type | Description |
        | :--- | :--- | :--- |
        | **temperature** | Continuous Numerical | อุณหภูมิของอากาศ (°C) |
        | **humidity** | Continuous Numerical | เปอร์เซ็นต์ความชื้นในอากาศ |
        | **wind_speed** | Continuous Numerical | ความเร็วลม |
        | **pressure** | Continuous Numerical | ความดันอากาศ (hPa) |
        | **weather_condition** | Nominal Categorical | สภาพอากาศ (Clear, Cloudy, Storm) |
        | **cloud_cover** | Continuous Numerical | ปริมาณเมฆปกคลุม (%) |
        | **season** | Nominal Categorical | ฤดูกาล (Rainy, Summer, Winter) |
        | **visibility** | Continuous Numerical | ระยะการมองเห็น (km) |
        | **uv_index** | Continuous Numerical | ดัชนีความเข้มรังสี UV |
        | **precipitation** | Continuous Numerical | ปริมาณน้ำฝนสะสม (%) |
        | **dew_point** | Continuous Numerical | อุณหภูมิจุดน้ำค้าง (°C) |
        | **location_type** | Nominal Categorical | สภาพพื้นที่ (Coastal, Inland, Mountain) |
        | **rain (Target)** | Nominal Categorical | **สถานะการเกิดฝน (เกิดฝน / ไม่เกิดฝน)** |
        """)

    # --- Section 4: Development Process ---
    st.markdown("### 🛠️ Development Workflow")
    tab1, tab2, tab3 = st.tabs([
        "1. Data Preprocessing",
        "2. Model Architecture",
        "3. Training Config"
    ])

    with tab1:
        st.markdown(
            "1. **จัดการ Missing Data:** \n"
            "   - Numerical: แทนที่ด้วย **Median** "
            "(เพื่อลดผลกระทบจาก Outlier)\n"
            "   - Categorical: แทนที่ด้วย **Mode** \n"
            "2. **Data Cleaning:** ลบข้อมูลซ้ำ (Duplicates) "
            "และจัดการ Outliers\n"
            "3. **Encoding:** \n"
            "   - ทำ **One-Hot Encoding** ในคอลัมน์ "
            "`weather_condition`, `season` และ `location_type` "
            "(รวมเป็น 18 Input Features)\n"
            "   - ไม่ทำ **Ordinal Encoding** "
            "เนื่องจากไม่มี Ordinal Categorical Data \n"
            "4. ใช้ **SMOTE** เพื่อแก้ปัญหา Data Imbalance\n"
            "5. ใช้ **Standard Scaling** "
            "ปรับช่วงของข้อมูลให้เหมาะสม"
        )
    with tab2:
        st.write(
            "โครงสร้าง Deep Learning แบบ "
            "Multi-Layer Perceptron (MLP):"
        )
        st.markdown(
            "- **Input Layer:** 18 Neurons "
            "(ตามจำนวน Feature หลังทำ Encoding)\n"
            "- **Hidden Layer 1:** 256 Neurons + ReLU + "
            "BatchNormalization + Dropout\n"
            "- **Hidden Layer 2:** 128 Neurons + ReLU + "
            "BatchNormalization + Dropout\n"
            "- **Hidden Layer 3:** 64 Neurons + ReLU + "
            "BatchNormalization + Dropout\n"
            "- **Output Layer:** 1 Neuron + **Sigmoid** "
            "(สำหรับ Binary Classification)"
        )
        st.caption(
            "หมายเหตุ: มีการใช้ BatchNormalization และ Dropout "
            "เพื่อป้องกันปัญหา Overfitting"
        )

    with tab3:
        st.success("✅ **Optimizer & Training Details**")
        st.write(
            "- **Optimizer:** Adam (Adaptive Moment Estimation)\n"
            "- **Loss Function:** Binary Crossentropy\n"
            "- **Training Specs:** Epochs = 100, "
            "Batch Size = 32\n"
            "- **Callbacks:** ใช้ **Early Stopping** "
            "เพื่อหยุดการ Train อัตโนมัติเมื่อค่า Loss "
            "บน Validation Set ไม่ลดลงต่อ"
        )

    st.markdown('---')

# ------------------ TEST ML ------------------
elif selected == "Test ML Model":
    st.markdown(
        "<h2 style='text-align: center;'>"
        "Health Risk Prediction with "
        "Ensemble ML Model</h2>",
        unsafe_allow_html=True
    )
    data = get_health_input()
    if st.button("Predict Health Risk"):
        with st.spinner('กำลังคำนวณด้วย Ensemble Model...'):
            data_scaled = health_scaler.transform(data)
            pred = ensemble_model.predict(data_scaled)[0]
            prob = ensemble_model.predict_proba(data_scaled)[0][1] * 100
            # ตกแต่งหน้าจอผลลัพธ์
            st.divider()
            if pred == 1:
                st.error(
                    f"### ⚠️ Disease Detected : "
                    f"พบความเสี่ยงโรค ({prob:.2f}%)"
                )
            else:
                st.success(
                    f"### ✅ Healthy : ร่างกายแข็งแรง "
                    f"({100-prob:.2f}%)"
                )
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------ TEST NN ------------------
elif selected == "Test ANN Model":
    st.markdown(
        "<h2 style='text-align: center;'>"
        "Weather Rain Prediction with "
        "ANN Model</h2>",
        unsafe_allow_html=True
    )

    w_data = get_weather_input()

    if st.button("Predict Rain/No Rain"):
        with st.spinner('ANN กำลังวิเคราะห์ชั้นบรรยากาศ...'):
            w_scaled = weather_scaler.transform(w_data)
            prob = ann_model.predict(w_scaled)[0][0] * 100
            pred = 1 if prob > 50 else 0

            st.divider()
            st.progress(int(prob))
            if pred == 1:
                st.warning(f"🌧️ Rain : มีโอกาสฝนตกสูงมาก: {prob:.2f}%")
            else:
                st.info(f"☀️ No Rain : โอกาสฝนตกน้อยมาก: {prob:.2f}%")
    st.markdown("</div>", unsafe_allow_html=True)
