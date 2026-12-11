"""
assistant.py
------------
Grounded, offline educational AI assistant for basic chest X-ray
and lung condition information in English and Telugu.
Never makes clinical diagnoses or fake medical claims.
"""

KNOWLEDGE_BASE = {
    "COVID": {
        "en": (
            "COVID-19 on chest X-rays often shows patchy or ground-glass opacities, "
            "frequently bilateral and peripheral in the lower lung zones. Common symptoms "
            "can include fever, cough, fatigue, and shortness of breath. Because X-ray "
            "findings overlap with other infections, clinical RT-PCR/antigen testing and "
            "a doctor's evaluation are essential."
        ),
        "te": (
            "ఛాతీ ఎక్స్-రేలలో COVID-19 తరచుగా ఊపిరితిత్తుల దిగువ మరియు అంచు భాగాలలో మబ్బుగా (ground-glass opacities) "
            "కనిపించవచ్చు. జ్వరం, దగ్గు, అలసట, శ్వాస ఆడకపోవడం వంటి లక్షణాలు ఉండవచ్చు. ఇతర ఇన్ఫెక్షన్లతో పోలిక "
            "ఉండే అవకాశం ఉన్నందున RT-PCR పరీక్ష మరియు వైద్యుని సలహా తప్పనిసరి."
        ),
    },
    "Lung_Opacity": {
        "en": (
            "Lung Opacity is a general radiographic term meaning an area of the lung appears "
            "whiter/hazier than normal on a chest X-ray instead of dark air-filled spaces. "
            "It can be caused by fluid, inflammation, infection, or tissue changes. A radiologist "
            "or physician interprets opacity alongside clinical history."
        ),
        "te": (
            "లంగ్ ఒపాసిటీ (Lung Opacity) అంటే ఛాతీ ఎక్స్-రేలో సాధారణంగా నల్లగా (గాలితో) కనిపించాల్సిన ఊపిరితిత్తుల "
            "భాగం కొంత తెల్లగా లేదా మబ్బుగా కనిపించడం. ద్రవం, వాపు లేదా ఇన్ఫెక్షన్ వంటి కారణాల వల్ల ఇది రావచ్చు. "
            "దీనిని వైద్యులు మరియు రేడియాలజిస్టులు రోగి లక్షణాలతో కలిపి నిర్ధారిస్తారు."
        ),
    },
    "Viral_Pneumonia": {
        "en": (
            "Viral Pneumonia is lung inflammation caused by a virus. On chest X-rays, it may "
            "appear as diffuse interstitial markings or patchy infiltrates in one or both lungs. "
            "Typical symptoms include fever, cough, and rapid breathing. A healthcare professional "
            "should evaluate any suspected pneumonia."
        ),
        "te": (
            "వైరల్ న్యుమోనియా అనేది వైరస్ వల్ల ఊపిరితిత్తులలో వచ్చే వాపు. ఛాతీ ఎక్స్-రేలో ఇది ఒకటి లేదా రెండు "
            "ఊపిరితిత్తులలో మచ్చలుగా లేదా గీతల మాదిరిగా కనిపించవచ్చు. జ్వరం, దగ్గు, వేగంగా శ్వాస తీసుకోవడం వంటి "
            "లక్షణాలు ఉండవచ్చు. అనుమానం ఉంటే వెంటనే వైద్యుడిని సంప్రదించాలి."
        ),
    },
    "Normal": {
        "en": (
            "A 'Normal' classification means the model did not detect prominent patterns of "
            "COVID-19, Lung Opacity, or Viral Pneumonia in the chest X-ray. However, automated "
            "models can miss subtle findings, so a Normal prediction does not rule out illness "
            "if you have symptoms."
        ),
        "te": (
            "'సాధారణం (Normal)' అంటే ఈ ఎక్స్-రేలో COVID-19, లంగ్ ఒపాసిటీ లేదా వైరల్ న్యుమోనియా సంకేతాలు మోడల్‌కు "
            "ప్రధానంగా కనిపించలేదని అర్థం. అయితే మోడల్‌కు సూక్ష్మ మార్పులు తెలియకపోవచ్చు కాబట్టి, లక్షణాలు ఉంటే "
            "వైద్యుడిని సంప్రదించడం అవసరం."
        ),
    },
    "gradcam": {
        "en": (
            "Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the regions of the "
            "chest X-ray that most influenced the ResNet50 model's prediction. Red/yellow areas "
            "indicate stronger model attention, while blue areas had less influence."
        ),
        "te": (
            "Grad-CAM అనేది ResNet50 మోడల్ అంచనా వేయడానికి ఛాతీ ఎక్స్-రేలోని ఏ భాగాలపై ఎక్కువ దృష్టి పెట్టిందో "
            "చూపించే హీట్‌మ్యాప్. ఎరుపు/పసుపు రంగులు ఎక్కువ ప్రభావం ఉన్న ప్రాంతాలను, నీలం రంగు తక్కువ ప్రభావం ఉన్న "
            "ప్రాంతాలను సూచిస్తాయి."
        ),
    },
    "quality": {
        "en": (
            "Image quality checking verifies that the uploaded file is a readable, sufficiently "
            "sharp, well-contrasted grayscale chest X-ray. Blurry, overly dark/bright, or heavily "
            "colored non-X-ray photos receive warnings because they reduce reliability."
        ),
        "te": (
            "చిత్ర నాణ్యత తనిఖీ ఫైల్ స్పష్టంగా ఉందా, సరిపోయే రిజల్యూషన్ మరియు కాంట్రాస్ట్ ఉందా అని చూస్తుంది. "
            "మసకగా ఉన్న లేదా రంగు ఫోటోలకు హెచ్చరికలు వస్తాయి."
        ),
    },
    "next_steps": {
        "en": (
            "This tool is strictly educational. If you or someone else has respiratory symptoms "
            "(fever, cough, chest pain, or difficulty breathing), please consult a qualified doctor "
            "or visit a healthcare clinic for proper clinical evaluation."
        ),
        "te": (
            "ఈ సాధనం విద్యా ప్రయోజనాల కోసం మాత్రమే. జ్వరం, దగ్గు, ఛాతీ నొప్పి లేదా శ్వాస ఇబ్బంది వంటి లక్షణాలు "
            "ఉంటే దయచేసి అర్హత కలిగిన వైద్యుడిని సంప్రదించండి."
        ),
    },
}

DISCLAIMERS = {
    "en": "Educational note: This AI assistant provides general information only and is not a substitute for professional medical advice or diagnosis.",
    "te": "విద్యా గమనిక: ఈ AI సహాయకుడు సాధారణ సమాచారాన్ని మాత్రమే అందిస్తుంది, ఇది వైద్య సలహా లేదా నిర్ధారణకు ప్రత్యామ్నాయం కాదు.",
}


def answer_question(question, lang="en", current_prediction=None):
    """Match a user question to grounded educational information in `lang` ('en' or 'te')."""
    lang = lang if lang in ("en", "te") else "en"
    q = (question or "").strip().lower()

    if not q:
        key = current_prediction if current_prediction in KNOWLEDGE_BASE else "next_steps"
        return {
            "answer": KNOWLEDGE_BASE[key][lang],
            "topic": key,
            "disclaimer": DISCLAIMERS[lang],
        }

    # Keyword matching across English & Telugu terms
    if any(k in q for k in ("covid", "corona", "rt-pcr", "కోవిడ్", "కరోనా")):
        topic = "COVID"
    elif any(k in q for k in ("opacity", "opacities", "hazy", "ఒపాసిటీ", "మబ్బు")):
        topic = "Lung_Opacity"
    elif any(k in q for k in ("pneumonia", "viral", "న్యుమోనియా", "వైరల్")):
        topic = "Viral_Pneumonia"
    elif any(k in q for k in ("normal", "healthy", "సాధారణ")):
        topic = "Normal"
    elif any(k in q for k in ("grad-cam", "gradcam", "heatmap", "red", "highlight", "హీట్‌మ్యాప్", "ఎరుపు")):
        topic = "gradcam"
    elif any(k in q for k in ("quality", "blur", "contrast", "నాణ్యత", "మసక")):
        topic = "quality"
    elif any(k in q for k in ("doctor", "next", "symptom", "treatment", "medicine", "వైద్య", "లక్షణ", "చికిత్స")):
        topic = "next_steps"
    elif current_prediction in KNOWLEDGE_BASE:
        topic = current_prediction
    else:
        topic = "next_steps"

    prefix = ""
    if current_prediction and current_prediction in KNOWLEDGE_BASE and topic == current_prediction:
        if lang == "te":
            prefix = f"ప్రస్తుత అంచనా ({current_prediction.replace('_', ' ')}): "
        else:
            prefix = f"Regarding your current result ({current_prediction.replace('_', ' ')}): "

    return {
        "answer": prefix + KNOWLEDGE_BASE[topic][lang],
        "topic": topic,
        "disclaimer": DISCLAIMERS[lang],
    }
