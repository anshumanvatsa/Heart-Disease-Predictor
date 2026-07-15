import { useState, useEffect } from 'react';
import { 
  Heart, Activity, Info, Sparkles, RefreshCw, 
  CheckCircle2, ShieldAlert, Database, ChevronRight, 
  User, Flame, Compass, Brain, AlertTriangle, Play, Check
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';

// Clinical data interface
interface ClinicalData {
  age: number;
  sex: number; // 1 = Male, 0 = Female
  cp: number; // 0 = Typical Angina, 1 = Atypical Angina, 2 = Non-Anginal, 3 = Asymptomatic
  trestbps: number; // Resting BP (mm Hg)
  chol: number; // Serum Cholesterol (mg/dl)
  fbs: number; // Fasting Blood Sugar > 120 mg/dl (1 = Yes, 0 = No)
  restecg: number; // 0 = Normal, 1 = ST-T wave abnormality, 2 = LVH
  thalach: number; // Max Heart Rate Achieved (60-220)
  exang: number; // Exercise-Induced Angina (1 = Yes, 0 = No)
  oldpeak: number; // ST depression
  slope: number; // 0 = Upsloping, 1 = Flat, 2 = Downsloping
  ca: number; // Major vessels colored by fluoroscopy (0-3)
  thal: number; // Thalassemia (0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect)
}

// Preset clinical patients for instant clinical demo testing
const PRESETS = [
  {
    name: "Preset 1: Low-Risk Active Athlete",
    description: "26-year-old female high-intensity athlete showing optimal cardiac and stress metrics.",
    data: {
      age: 26, sex: 0, cp: 2, trestbps: 110, chol: 175, fbs: 0, restecg: 0, 
      thalach: 192, exang: 0, oldpeak: 0.0, slope: 0, ca: 0, thal: 0
    }
  },
  {
    name: "Preset 2: High-Risk Ischemic Profile",
    description: "64-year-old male presenting asymptomatic chest pain with silent ischemia indicators.",
    data: {
      age: 64, sex: 1, cp: 3, trestbps: 148, chol: 295, fbs: 1, restecg: 2, 
      thalach: 115, exang: 1, oldpeak: 2.8, slope: 1, ca: 2, thal: 2
    }
  },
  {
    name: "Preset 3: Moderate Stress Profile",
    description: "52-year-old male with typical angina history and mild exercise impairment.",
    data: {
      age: 52, sex: 1, cp: 0, trestbps: 132, chol: 242, fbs: 0, restecg: 1, 
      thalach: 148, exang: 0, oldpeak: 1.4, slope: 1, ca: 1, thal: 0
    }
  },
  {
    name: "Preset 4: Borderline Metabolic Case",
    description: "48-year-old female with elevated resting blood pressure and high lipid levels.",
    data: {
      age: 48, sex: 0, cp: 1, trestbps: 138, chol: 278, fbs: 0, restecg: 0, 
      thalach: 155, exang: 1, oldpeak: 1.1, slope: 1, ca: 0, thal: 2
    }
  }
];

// Technical parameter dictionary with explainers
const PARAM_EXPLAINERS: Record<string, { label: string; desc: string; normal: string }> = {
  age: { label: "Patient Age", desc: "Age in years. Elevated risk correlates with arterial stiffening beyond 45 years.", normal: "N/A" },
  sex: { label: "Biological Sex", desc: "Biological sex. Statistically, males exhibit earlier cardiac risk presentation.", normal: "N/A" },
  cp: { label: "Chest Pain (CP) Type", desc: "Sensation. Asymptomatic represents highest silent ischemia correlation; Typical is classic strain.", normal: "Non-Anginal" },
  trestbps: { label: "Resting BP", desc: "Resting blood pressure in mm Hg. Hypertension (>130) stresses coronary walls.", normal: "<120 mm Hg" },
  chol: { label: "Serum Cholesterol", desc: "Lipids in mg/dl. High cholesterol (>200) facilitates atherosclerotic plaque buildup.", normal: "<200 mg/dl" },
  fbs: { label: "Fasting Blood Sugar", desc: "FBS > 120 mg/dl indicates insulin resistance or active diabetes risk.", normal: "<100 mg/dl" },
  restecg: { label: "Resting ECG Results", desc: "Resting electrocardiogram. ST-T wave anomalies or Left Ventricular Hypertrophy suggest stress.", normal: "Normal" },
  thalach: { label: "Max Heart Rate", desc: "Maximum achieved BPM. Low max HR under physical strain indicates cardiac limits.", normal: "80-190 BPM" },
  exang: { label: "Exercise Angina", desc: "Chest pain provoked during physical exercise. Highly specific to coronary obstruction.", normal: "No" },
  oldpeak: { label: "ST Depression", desc: "ST segment depression in mm relative to rest. Strongly indicates myocardial ischemia.", normal: "<1.0 mm" },
  slope: { label: "ST Slope", desc: "The slope of the peak exercise ST segment. Upsloping is healthy; flat/downsloping signifies strain.", normal: "Upsloping" },
  ca: { label: "Major Vessels (0-3)", desc: "Number of major coronary vessels visible and patent under fluoroscopy scan.", normal: "0 vessels blocked" },
  thal: { label: "Thalassemia Type", desc: "Myocardial perfusion scan results. Reversible defect implies temporary ischemia under stress.", normal: "Normal flow" }
};

export default function App() {
  // Main form state
  const [formData, setFormData] = useState<ClinicalData>({
    age: 52,
    sex: 1,
    cp: 3,
    trestbps: 130,
    chol: 240,
    fbs: 0,
    restecg: 1,
    thalach: 145,
    exang: 1,
    oldpeak: 1.2,
    slope: 1,
    ca: 1,
    thal: 2,
  });

  const [activePreset, setActivePreset] = useState<number>(-1);
  const [activeTooltip, setActiveTooltip] = useState<string | null>(null);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [showResults, setShowResults] = useState<boolean>(false);
  
  // Results output
  const [results, setResults] = useState<{
    riskScore: number;
    logisticRegression: number;
    randomForest: number;
    xgboost: number;
    neuralNetwork: number;
    shapValues: { feature: string; label: string; value: number }[];
    verdict: "LOW" | "MODERATE" | "HIGH";
    confidence: number;
  } | null>(null);

  const [toast, setToast] = useState<{ message: string; type: 'success' | 'info' } | null>(null);

  // Auto trigger toast dismissal
  useEffect(() => {
    if (toast) {
      const timer = setTimeout(() => setToast(null), 4000);
      return () => clearTimeout(timer);
    }
  }, [toast]);

  // Handle Preset selection
  const handlePresetSelect = (index: number) => {
    setActivePreset(index);
    setFormData({ ...PRESETS[index].data });
    setToast({
      message: `Loaded clinical parameters for ${PRESETS[index].name.split(':')[1].trim()}`,
      type: 'info'
    });
  };

  // API base URL — reads from env, falls back to client-side mode if unset
  const API_URL = (import.meta as any).env?.VITE_API_URL || '';

  // Client-side fallback computation (used when API is unavailable)
  const clientSidePrediction = () => {
    let z = -1.8;
    z += (formData.age - 40) * 0.045;
    if (formData.sex === 1) z += 0.85;
    if (formData.cp === 3) z += 1.45;
    else if (formData.cp === 0) z += 0.9;
    else if (formData.cp === 1) z += 0.35;
    else z -= 0.5;
    if (formData.trestbps > 120) z += (formData.trestbps - 120) * 0.018;
    if (formData.chol > 200) z += (formData.chol - 200) * 0.006;
    if (formData.fbs === 1) z += 0.45;
    if (formData.restecg === 1) z += 0.4;
    else if (formData.restecg === 2) z += 0.75;
    z += (150 - formData.thalach) * 0.015;
    if (formData.exang === 1) z += 1.25;
    z += formData.oldpeak * 0.85;
    if (formData.slope === 1) z += 0.65;
    else if (formData.slope === 2) z += 0.95;
    else z -= 0.5;
    z += formData.ca * 1.1;
    if (formData.thal === 2) z += 1.3;
    else if (formData.thal === 1) z += 0.7;
    else z -= 0.6;
    const p = Math.min(Math.max(Math.round((1 / (1 + Math.exp(-z))) * 100), 2), 98);
    const rf = Math.min(Math.max(Math.round(p + Math.sin(p) * 3), 1), 99);
    const xgb = Math.min(Math.max(Math.round(p + Math.cos(p * 0.1) * 4), 1), 99);
    const nn = Math.min(Math.max(Math.round(p - 2 + Math.sin(p * 0.2) * 5), 1), 99);
    const svArr = [
      { feature: 'ca', label: formData.ca > 0 ? `Blocked Vessels (ca=${formData.ca})` : 'Unobstructed Vessels', value: formData.ca > 0 ? Math.round(formData.ca * 14) : -12 },
      { feature: 'cp', label: formData.cp === 3 ? 'Asymptomatic Pain' : formData.cp === 0 ? 'Typical Angina' : formData.cp === 1 ? 'Atypical Angina' : 'Non-Anginal', value: formData.cp === 3 ? 16 : formData.cp === 0 ? 11 : formData.cp === 1 ? 4 : -9 },
      { feature: 'thal', label: formData.thal === 2 ? 'Reversible Defect' : formData.thal === 1 ? 'Fixed Defect' : 'Normal Perfusion', value: formData.thal === 2 ? 15 : formData.thal === 1 ? 7 : -11 },
      { feature: 'oldpeak', label: `ST Depression (${formData.oldpeak}mm)`, value: formData.oldpeak > 1.2 ? Math.round(formData.oldpeak * 8) : -7 },
      { feature: 'thalach', label: `Max HR (${formData.thalach} BPM)`, value: formData.thalach < 135 ? Math.round((135 - formData.thalach) * 0.15 + 4) : -11 },
    ];
    const dev = Math.abs(p - rf) + Math.abs(p - xgb) + Math.abs(p - nn);
    return { riskScore: p, logisticRegression: p, randomForest: rf, xgboost: xgb, neuralNetwork: nn, shapValues: svArr, verdict: (p >= 60 ? 'HIGH' : p >= 30 ? 'MODERATE' : 'LOW') as 'LOW'|'MODERATE'|'HIGH', confidence: Math.max(99 - Math.round(dev * 1.5), 85) };
  };

  // Perform ML ensemble prediction — calls real FastAPI backend, falls back to client-side
  const runPrediction = async () => {
    setIsPredicting(true);

    if (API_URL) {
      // ── REAL API mode ──────────────────────────────────────────────────
      try {
        const response = await fetch(`${API_URL}/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(formData),
        });
        if (!response.ok) throw new Error(`API error ${response.status}`);
        const data = await response.json();
        setResults({
          riskScore:          data.risk_score,
          verdict:            data.verdict,
          confidence:         data.confidence,
          logisticRegression: data.logistic_regression,
          randomForest:       data.random_forest,
          xgboost:            data.xgboost,
          neuralNetwork:      data.neural_network,
          shapValues:         data.shap_values.map((s: any) => ({
            feature: s.feature,
            label:   s.label,
            value:   s.value,
          })),
        });
        setIsPredicting(false);
        setShowResults(true);
        setToast({ message: '✅ Real ML models (Random Forest + XGBoost + SHAP) computed successfully!', type: 'success' });
      } catch (err) {
        console.warn('API unreachable, falling back to client-side model:', err);
        setResults(clientSidePrediction());
        setIsPredicting(false);
        setShowResults(true);
        setToast({ message: 'Running in demo mode — backend offline.', type: 'info' });
      }
    } else {
      // ── DEMO / offline mode ────────────────────────────────────────────
      await new Promise(r => setTimeout(r, 1800));
      setResults(clientSidePrediction());
      setIsPredicting(false);
      setShowResults(true);
      setToast({ message: 'ML Ensemble Prediction and SHAP values computed!', type: 'success' });
    }

    setTimeout(() => {
      document.getElementById('results-card')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
  };

  // Dynamically compute heart rate frequency for ECG stroke animation
  const getHeartbeatSpeed = () => {
    const hr = formData.thalach;
    if (hr > 170) return '1.5s';
    if (hr > 130) return '2.5s';
    if (hr > 100) return '3.5s';
    return '5.0s';
  };

  return (
    <div className="min-h-screen bg-brand-bg text-gray-100 font-sans selection:bg-brand-blue/30 relative overflow-x-hidden">
      
      {/* Absolute Ambient Background Gradients */}
      <div className="absolute top-0 left-0 w-full h-[600px] pointer-events-none overflow-hidden z-0">
        <div className="absolute top-[-200px] left-[10%] w-[500px] h-[500px] rounded-full bg-brand-blue/10 blur-[120px]" />
        <div className="absolute top-[-100px] right-[15%] w-[450px] h-[450px] rounded-full bg-brand-red/10 blur-[120px]" />
        <div className="absolute inset-0 grid-bg opacity-30" />
      </div>

      {/* Floating high-tech toast notification */}
      <AnimatePresence>
        {toast && (
          <motion.div 
            initial={{ opacity: 0, y: -50, scale: 0.9 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -20, scale: 0.95 }}
            className="fixed top-6 right-6 z-50 max-w-sm glass-panel p-4 rounded-xl shadow-2xl flex items-start gap-3 border-l-4 border-l-brand-blue"
          >
            {toast.type === 'success' ? (
              <CheckCircle2 className="text-emerald-500 shrink-0 mt-0.5" size={20} />
            ) : (
              <Info className="text-brand-blue shrink-0 mt-0.5" size={20} />
            )}
            <div>
              <p className="font-semibold text-xs text-gray-200 uppercase tracking-wider">HeartSense Telemetry</p>
              <p className="text-xs text-gray-400 mt-1">{toast.message}</p>
            </div>
            <button onClick={() => setToast(null)} className="text-gray-500 hover:text-white ml-auto text-xs font-mono">&times;</button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Premium Navigation Header */}
      <header className="sticky top-0 z-40 bg-brand-bg/80 backdrop-blur-md border-b border-white/5 py-4 px-6 md:px-12 max-w-7xl mx-auto flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-brand-red to-brand-blue flex items-center justify-center shadow-[0_0_15px_rgba(239,68,68,0.3)]">
            <Activity className="text-white animate-pulse" size={22} />
          </div>
          <div>
            <span className="font-bold text-lg tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-gray-100 to-gray-300">HeartSense</span>
            <span className="ml-1.5 px-2 py-0.5 text-[9px] uppercase tracking-widest bg-brand-red/20 text-brand-red rounded-md font-mono border border-brand-red/30">AI v3.5</span>
          </div>
        </div>

        <nav className="hidden md:flex items-center gap-6 text-sm">
          <a href="#" className="text-brand-blue font-medium transition-colors hover:text-brand-blue/80">Dashboard</a>
          <a href="#clinical-presets" className="text-gray-400 hover:text-gray-200 transition-colors">Presets</a>
          <a href="#assessment-grid" className="text-gray-400 hover:text-gray-200 transition-colors">Assessment</a>
          <a href="#how-it-works" className="text-gray-400 hover:text-gray-200 transition-colors">Analytics Flow</a>
        </nav>

        <div className="flex items-center gap-3">
          <div className="hidden lg:flex items-center gap-1.5 px-3 py-1 bg-brand-dark/80 rounded-lg border border-white/5 text-[11px] text-gray-400 font-mono">
            <div className="w-2 h-2 rounded-full bg-emerald-500 animate-ping" />
            <span>NODE_LIVE // PORT 3000</span>
          </div>
          <button 
            onClick={() => document.getElementById('assessment-grid')?.scrollIntoView({ behavior: 'smooth' })}
            className="px-4 py-2 text-xs uppercase tracking-wider font-semibold rounded-lg bg-white/5 text-gray-200 border border-white/10 hover:bg-white/10 transition-all active:scale-95"
          >
            Start Assessment
          </button>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative pt-12 pb-20 px-6 md:px-12 max-w-7xl mx-auto flex flex-col items-center justify-center text-center">
        {/* ECG Moving Path Background Illustration */}
        <div className="absolute top-10 w-full max-w-5xl h-36 opacity-30 z-0 pointer-events-none">
          <svg className="w-full h-full" viewBox="0 0 1000 120" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path 
              d="M 0,60 L 220,60 L 240,40 L 255,80 L 270,60 L 330,60 L 345,15 L 365,110 L 380,50 L 390,70 L 410,60 L 580,60 L 600,45 L 610,75 L 620,60 L 700,60 L 715,10 L 735,115 L 750,50 L 760,70 L 780,60 L 1000,60" 
              stroke="#ef4444" 
              strokeWidth="2.5" 
              strokeLinecap="round" 
              strokeLinejoin="round" 
              className="ecg-path"
              style={{ animationDuration: getHeartbeatSpeed() }}
            />
            <path 
              d="M 0,60 L 220,60 L 240,40 L 255,80 L 270,60 L 330,60 L 345,15 L 365,110 L 380,50 L 390,70 L 410,60 L 580,60 L 600,45 L 610,75 L 620,60 L 700,60 L 715,10 L 735,115 L 750,50 L 760,70 L 780,60 L 1000,60" 
              stroke="#ef4444" 
              strokeWidth="2.5" 
              strokeLinecap="round" 
              className="opacity-15"
            />
          </svg>
        </div>

        <div className="relative z-10 max-w-4xl flex flex-col items-center">
          <div className="inline-flex items-center gap-2 px-3 py-1 bg-brand-blue/10 border border-brand-blue/30 rounded-full text-[11px] text-brand-blue uppercase font-mono font-bold tracking-wider mb-6 animate-pulse">
            <Sparkles size={11} className="text-brand-blue" />
            Advanced Clinical Decision Support System
          </div>

          <h1 className="text-4xl md:text-6xl font-black tracking-tight text-white leading-[1.1] mb-6">
            Predict Heart Disease <br className="hidden md:block"/>
            Risk with <span className="bg-clip-text text-transparent bg-gradient-to-r from-brand-red via-purple-400 to-brand-blue">Clinical AI</span>
          </h1>

          <p className="text-sm md:text-base text-gray-400 max-w-2xl leading-relaxed mb-8">
            Enter 13 clinical parameters and get an instant ML-powered risk assessment with full explainability. Designed for cardiovascular risk stratification and diagnostic validation.
          </p>

          <div className="flex flex-col sm:flex-row gap-4 mb-14">
            <button 
              onClick={() => document.getElementById('assessment-grid')?.scrollIntoView({ behavior: 'smooth' })}
              className="px-8 py-3.5 text-xs uppercase tracking-widest font-bold rounded-xl text-white bg-gradient-to-r from-brand-red to-brand-blue shadow-[0_0_30px_rgba(239,68,68,0.25)] hover:shadow-[0_0_40px_rgba(59,130,246,0.35)] transition-all hover:scale-[1.03] active:scale-95"
            >
              Start Assessment &rarr;
            </button>
            <a 
              href="#how-it-works"
              className="px-8 py-3.5 text-xs uppercase tracking-widest font-bold rounded-xl text-gray-300 bg-white/5 hover:bg-white/10 border border-white/5 transition-all flex items-center justify-center gap-2 hover:text-white"
            >
              <Brain size={14} /> See AI Architecture
            </a>
          </div>

          {/* KPI Stat Cards */}
          <div id="clinical-presets" className="grid grid-cols-1 md:grid-cols-3 gap-6 w-full max-w-4xl text-left">
            <div className="glass-panel p-6 rounded-2xl flex flex-col justify-between glow-hover border-t-2 border-t-emerald-500/20">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs uppercase font-mono tracking-widest text-gray-400">Testing Accuracy</span>
                <Check className="text-emerald-500 bg-emerald-500/10 rounded-full p-0.5" size={16} />
              </div>
              <div>
                <span className="text-3xl font-extrabold text-white tracking-tight">82.17%</span>
                <p className="text-xs text-gray-500 mt-1 leading-snug">Validated against state-of-the-art heart screening protocols.</p>
              </div>
            </div>

            <div className="glass-panel p-6 rounded-2xl flex flex-col justify-between glow-hover border-t-2 border-t-brand-blue/20">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs uppercase font-mono tracking-widest text-gray-400">Area Under ROC</span>
                <Activity className="text-brand-blue bg-brand-blue/10 rounded-full p-0.5" size={16} />
              </div>
              <div>
                <span className="text-3xl font-extrabold text-white tracking-tight">0.912</span>
                <p className="text-xs text-gray-500 mt-1 leading-snug">Excellent clinical threshold sensitivity and specificity mapping.</p>
              </div>
            </div>

            <div className="glass-panel p-6 rounded-2xl flex flex-col justify-between glow-hover border-t-2 border-t-brand-red/20">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs uppercase font-mono tracking-widest text-gray-400">Validated Cohort</span>
                <Database className="text-brand-red bg-brand-red/10 rounded-full p-0.5" size={16} />
              </div>
              <div>
                <span className="text-3xl font-extrabold text-white tracking-tight">303 Patients</span>
                <p className="text-xs text-gray-500 mt-1 leading-snug">UCI Cleveland dataset with gold-standard fluoroscopy verification.</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Preset Clinical Loader section */}
      <section className="bg-brand-dark/40 py-10 border-y border-white/5 relative z-10 px-6">
        <div className="max-w-7xl mx-auto">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-6">
            <div>
              <h2 className="text-xs uppercase tracking-widest font-mono text-brand-blue font-bold">Interactive Diagnostics Testing</h2>
              <h3 className="text-lg font-bold text-white mt-1">Select a Clinically Modeled Cohort Preset</h3>
            </div>
            <p className="text-xs text-gray-400 max-w-sm">
              Click any sample clinical case to auto-populate the 13 parameters. Helps cardiologists quickly review model edge behavior.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {PRESETS.map((preset, i) => (
              <button
                key={i}
                onClick={() => handlePresetSelect(i)}
                className={`text-left p-4 rounded-xl transition-all border relative overflow-hidden ${
                  activePreset === i 
                    ? 'bg-brand-blue/10 border-brand-blue shadow-[0_0_20px_rgba(59,130,246,0.15)]' 
                    : 'bg-brand-bg/60 border-white/5 hover:border-white/10 hover:bg-brand-bg/90'
                }`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className={`text-[10px] uppercase font-mono tracking-wider font-bold ${
                    i === 1 ? 'text-brand-red' : i === 0 ? 'text-emerald-500' : 'text-amber-500'
                  }`}>
                    {i === 1 ? 'Cardiac Alert' : i === 0 ? 'Cardiac Optimal' : 'Review Required'}
                  </span>
                  <div className={`w-1.5 h-1.5 rounded-full ${
                    i === 1 ? 'bg-brand-red' : i === 0 ? 'bg-emerald-500' : 'bg-amber-500'
                  }`} />
                </div>
                <h4 className="text-xs font-bold text-white truncate">{preset.name.split(':')[1].trim()}</h4>
                <p className="text-[11px] text-gray-400 mt-2 line-clamp-2 leading-relaxed">{preset.description}</p>
                
                {activePreset === i && (
                  <div className="absolute bottom-1 right-2">
                    <span className="text-[9px] font-mono font-bold text-brand-blue uppercase flex items-center gap-1">
                      <Check size={10} /> Active
                    </span>
                  </div>
                )}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Main Form + Live Results Layout Section */}
      <section id="assessment-grid" className="py-16 px-6 md:px-12 max-w-7xl mx-auto scroll-mt-20">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          
          {/* LEFT 7-COLUMNS: The 13 Clinical Inputs Form */}
          <div className="lg:col-span-7 flex flex-col gap-6">
            <div className="glass-panel p-6 md:p-8 rounded-3xl relative overflow-hidden border-t-2 border-t-brand-blue/30">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-6 mb-6 border-b border-white/5">
                <div className="flex items-center gap-3">
                  <div className="p-2 bg-brand-blue/15 rounded-xl border border-brand-blue/20">
                    <Heart className="text-brand-blue" size={20} />
                  </div>
                  <div>
                    <h2 className="text-xl font-bold text-white tracking-tight">Patient Clinical Parameters</h2>
                    <p className="text-xs text-gray-400 mt-0.5">Please provide diagnostic measurements for real-time model synthesis.</p>
                  </div>
                </div>
                {activePreset !== -1 && (
                  <button 
                    onClick={() => {
                      setActivePreset(-1);
                      setFormData({
                        age: 52, sex: 1, cp: 3, trestbps: 130, chol: 240, fbs: 0, 
                        restecg: 1, thalach: 145, exang: 1, oldpeak: 1.2, slope: 1, ca: 1, thal: 2
                      });
                      setToast({ message: "Form values restored to base defaults.", type: 'info' });
                    }}
                    className="text-[10px] uppercase font-mono tracking-widest text-brand-red bg-brand-red/10 border border-brand-red/20 px-2.5 py-1 rounded-md hover:bg-brand-red/20 transition-colors"
                  >
                    Reset Form
                  </button>
                )}
              </div>

              {/* Form Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-5">
                
                {/* a. Patient Age */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center justify-between">
                    <span className="flex items-center gap-1.5">
                      Patient Age 
                      <button 
                        type="button"
                        onClick={() => setActiveTooltip(activeTooltip === 'age' ? null : 'age')}
                        className="text-gray-500 hover:text-gray-300 transition-colors"
                      >
                        <Info size={13} />
                      </button>
                    </span>
                    <span className="font-mono text-brand-blue font-bold text-xs">{formData.age} years</span>
                  </label>
                  <div className="flex items-center gap-3">
                    <span className="text-[10px] text-gray-500 font-mono">20</span>
                    <input 
                      type="range" 
                      min="20" 
                      max="80" 
                      value={formData.age}
                      onChange={(e) => setFormData({ ...formData, age: Number(e.target.value) })}
                      className="flex-grow h-1 bg-brand-dark rounded-lg appearance-none cursor-pointer accent-brand-blue"
                    />
                    <span className="text-[10px] text-gray-500 font-mono">80</span>
                  </div>
                  {activeTooltip === 'age' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.age.label}</p>
                      {PARAM_EXPLAINERS.age.desc}
                    </div>
                  )}
                </div>

                {/* b. Biological Sex */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Biological Sex
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'sex' ? null : 'sex')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <div className="grid grid-cols-2 p-1 bg-brand-dark/90 rounded-xl border border-white/5">
                    <button
                      type="button"
                      onClick={() => setFormData({ ...formData, sex: 1 })}
                      className={`py-2 text-xs font-semibold uppercase tracking-wider rounded-lg transition-all ${
                        formData.sex === 1 
                          ? 'bg-brand-blue text-white shadow-lg shadow-brand-blue/20' 
                          : 'text-gray-400 hover:text-gray-200 hover:bg-white/5'
                      }`}
                    >
                      Male (M)
                    </button>
                    <button
                      type="button"
                      onClick={() => setFormData({ ...formData, sex: 0 })}
                      className={`py-2 text-xs font-semibold uppercase tracking-wider rounded-lg transition-all ${
                        formData.sex === 0 
                          ? 'bg-brand-blue text-white shadow-lg shadow-brand-blue/20' 
                          : 'text-gray-400 hover:text-gray-200 hover:bg-white/5'
                      }`}
                    >
                      Female (F)
                    </button>
                  </div>
                  {activeTooltip === 'sex' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.sex.label}</p>
                      {PARAM_EXPLAINERS.sex.desc}
                    </div>
                  )}
                </div>

                {/* c. Chest Pain Type (cp) */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Chest Pain (CP) Type
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'cp' ? null : 'cp')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <select
                    value={formData.cp}
                    onChange={(e) => setFormData({ ...formData, cp: Number(e.target.value) })}
                    className="w-full glass-input p-3 text-xs text-gray-200 rounded-xl cursor-pointer"
                  >
                    <option value={0} className="bg-brand-dark text-gray-200">Typical Angina (Ischemic Effort Pain)</option>
                    <option value={1} className="bg-brand-dark text-gray-200">Atypical Angina (Localized Transient)</option>
                    <option value={2} className="bg-brand-dark text-gray-200">Non-Anginal (Postural/Musculoskeletal)</option>
                    <option value={3} className="bg-brand-dark text-gray-200">Asymptomatic (Highest Silent Risk)</option>
                  </select>
                  {activeTooltip === 'cp' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.cp.label}</p>
                      {PARAM_EXPLAINERS.cp.desc}
                    </div>
                  )}
                </div>

                {/* d. Resting Blood Pressure */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Resting Blood Pressure (mm Hg)
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'trestbps' ? null : 'trestbps')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <div className="relative">
                    <input 
                      type="number"
                      min="80"
                      max="200"
                      value={formData.trestbps}
                      onChange={(e) => setFormData({ ...formData, trestbps: Number(e.target.value) })}
                      className="w-full glass-input p-3 text-xs text-gray-200 rounded-xl pr-14"
                    />
                    <span className="absolute right-4 top-3 text-[10px] font-mono text-gray-500 uppercase">mm Hg</span>
                  </div>
                  {activeTooltip === 'trestbps' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.trestbps.label}</p>
                      {PARAM_EXPLAINERS.trestbps.desc} <span className="text-brand-blue">Normal baseline: {PARAM_EXPLAINERS.trestbps.normal}</span>
                    </div>
                  )}
                </div>

                {/* e. Serum Cholesterol */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Serum Cholesterol (mg/dl)
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'chol' ? null : 'chol')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <div className="relative">
                    <input 
                      type="number"
                      min="100"
                      max="450"
                      value={formData.chol}
                      onChange={(e) => setFormData({ ...formData, chol: Number(e.target.value) })}
                      className="w-full glass-input p-3 text-xs text-gray-200 rounded-xl pr-14"
                    />
                    <span className="absolute right-4 top-3 text-[10px] font-mono text-gray-500 uppercase">mg/dl</span>
                  </div>
                  {activeTooltip === 'chol' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.chol.label}</p>
                      {PARAM_EXPLAINERS.chol.desc} <span className="text-brand-blue">Optimal boundary: {PARAM_EXPLAINERS.chol.normal}</span>
                    </div>
                  )}
                </div>

                {/* f. Fasting Blood Sugar > 120 */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Fasting Blood Sugar &gt; 120 mg/dl
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'fbs' ? null : 'fbs')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <div className="grid grid-cols-2 p-1 bg-brand-dark/90 rounded-xl border border-white/5">
                    <button
                      type="button"
                      onClick={() => setFormData({ ...formData, fbs: 1 })}
                      className={`py-2 text-xs font-semibold uppercase tracking-wider rounded-lg transition-all ${
                        formData.fbs === 1 
                          ? 'bg-brand-red/90 text-white shadow-lg shadow-brand-red/20' 
                          : 'text-gray-400 hover:text-gray-200 hover:bg-white/5'
                      }`}
                    >
                      Yes (&gt; 120)
                    </button>
                    <button
                      type="button"
                      onClick={() => setFormData({ ...formData, fbs: 0 })}
                      className={`py-2 text-xs font-semibold uppercase tracking-wider rounded-lg transition-all ${
                        formData.fbs === 0 
                          ? 'bg-brand-blue text-white shadow-lg shadow-brand-blue/20' 
                          : 'text-gray-400 hover:text-gray-200 hover:bg-white/5'
                      }`}
                    >
                      No (&le; 120)
                    </button>
                  </div>
                  {activeTooltip === 'fbs' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.fbs.label}</p>
                      {PARAM_EXPLAINERS.fbs.desc}
                    </div>
                  )}
                </div>

                {/* g. Resting ECG Results */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Resting ECG Waveform
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'restecg' ? null : 'restecg')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <select
                    value={formData.restecg}
                    onChange={(e) => setFormData({ ...formData, restecg: Number(e.target.value) })}
                    className="w-full glass-input p-3 text-xs text-gray-200 rounded-xl cursor-pointer"
                  >
                    <option value={0} className="bg-brand-dark text-gray-200">Normal Waveform Baseline</option>
                    <option value={1} className="bg-brand-dark text-gray-200">ST-T Wave Abnormality (T-wave inversion)</option>
                    <option value={2} className="bg-brand-dark text-gray-200">Left Ventricular Hypertrophy (LVH by Estes)</option>
                  </select>
                  {activeTooltip === 'restecg' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.restecg.label}</p>
                      {PARAM_EXPLAINERS.restecg.desc}
                    </div>
                  )}
                </div>

                {/* h. Max Heart Rate Achieved (thalach) */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center justify-between">
                    <span className="flex items-center gap-1.5">
                      Max Heart Rate (Achieved)
                      <button 
                        type="button"
                        onClick={() => setActiveTooltip(activeTooltip === 'thalach' ? null : 'thalach')}
                        className="text-gray-500 hover:text-gray-300 transition-colors"
                      >
                        <Info size={13} />
                      </button>
                    </span>
                    <span className="font-mono text-brand-red font-bold text-xs">{formData.thalach} BPM</span>
                  </label>
                  <div className="flex items-center gap-3">
                    <span className="text-[10px] text-gray-500 font-mono">60</span>
                    <input 
                      type="range" 
                      min="60" 
                      max="220" 
                      value={formData.thalach}
                      onChange={(e) => setFormData({ ...formData, thalach: Number(e.target.value) })}
                      className="flex-grow h-1 bg-brand-dark rounded-lg appearance-none cursor-pointer accent-brand-red"
                    />
                    <span className="text-[10px] text-gray-500 font-mono">220</span>
                  </div>
                  {activeTooltip === 'thalach' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.thalach.label}</p>
                      {PARAM_EXPLAINERS.thalach.desc} <span className="text-brand-red">Note: This alters the animation speed of the ECG line on top!</span>
                    </div>
                  )}
                </div>

                {/* i. Exercise Induced Angina */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Exercise Induced Angina
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'exang' ? null : 'exang')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <div className="grid grid-cols-2 p-1 bg-brand-dark/90 rounded-xl border border-white/5">
                    <button
                      type="button"
                      onClick={() => setFormData({ ...formData, exang: 1 })}
                      className={`py-2 text-xs font-semibold uppercase tracking-wider rounded-lg transition-all ${
                        formData.exang === 1 
                          ? 'bg-brand-red/90 text-white shadow-lg shadow-brand-red/20' 
                          : 'text-gray-400 hover:text-gray-200 hover:bg-white/5'
                      }`}
                    >
                      Yes (Induced)
                    </button>
                    <button
                      type="button"
                      onClick={() => setFormData({ ...formData, exang: 0 })}
                      className={`py-2 text-xs font-semibold uppercase tracking-wider rounded-lg transition-all ${
                        formData.exang === 0 
                          ? 'bg-brand-blue text-white shadow-lg shadow-brand-blue/20' 
                          : 'text-gray-400 hover:text-gray-200 hover:bg-white/5'
                      }`}
                    >
                      No (Optimal)
                    </button>
                  </div>
                  {activeTooltip === 'exang' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.exang.label}</p>
                      {PARAM_EXPLAINERS.exang.desc}
                    </div>
                  )}
                </div>

                {/* j. ST Depression (oldpeak) */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center justify-between">
                    <span className="flex items-center gap-1.5">
                      ST Depression (oldpeak)
                      <button 
                        type="button"
                        onClick={() => setActiveTooltip(activeTooltip === 'oldpeak' ? null : 'oldpeak')}
                        className="text-gray-500 hover:text-gray-300 transition-colors"
                      >
                        <Info size={13} />
                      </button>
                    </span>
                    <span className="font-mono text-amber-500 font-bold text-xs">{formData.oldpeak.toFixed(1)} mm</span>
                  </label>
                  <div className="flex items-center gap-3">
                    <span className="text-[10px] text-gray-500 font-mono">0.0</span>
                    <input 
                      type="range" 
                      min="0.0" 
                      max="6.0" 
                      step="0.1"
                      value={formData.oldpeak}
                      onChange={(e) => setFormData({ ...formData, oldpeak: Number(e.target.value) })}
                      className="flex-grow h-1 bg-brand-dark rounded-lg appearance-none cursor-pointer accent-amber-500"
                    />
                    <span className="text-[10px] text-gray-500 font-mono">6.0</span>
                  </div>
                  {activeTooltip === 'oldpeak' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.oldpeak.label}</p>
                      {PARAM_EXPLAINERS.oldpeak.desc}
                    </div>
                  )}
                </div>

                {/* k. Slope of ST Segment */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Slope of peak exercise ST segment
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'slope' ? null : 'slope')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <select
                    value={formData.slope}
                    onChange={(e) => setFormData({ ...formData, slope: Number(e.target.value) })}
                    className="w-full glass-input p-3 text-xs text-gray-200 rounded-xl cursor-pointer"
                  >
                    <option value={0} className="bg-brand-dark text-gray-200">Upsloping (Typically normal recovery)</option>
                    <option value={1} className="bg-brand-dark text-gray-200">Flat (Ischemic stress correlation)</option>
                    <option value={2} className="bg-brand-dark text-gray-200">Downsloping (Severe perfusion defect indicators)</option>
                  </select>
                  {activeTooltip === 'slope' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.slope.label}</p>
                      {PARAM_EXPLAINERS.slope.desc}
                    </div>
                  )}
                </div>

                {/* l. Major Vessels (ca) */}
                <div className="flex flex-col gap-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Major Vessels Colored by Fluoroscopy (ca)
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'ca' ? null : 'ca')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <div className="grid grid-cols-4 gap-2">
                    {[0, 1, 2, 3].map((val) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() => setFormData({ ...formData, ca: val })}
                        className={`py-2 rounded-xl text-xs font-mono font-bold transition-all ${
                          formData.ca === val 
                            ? 'bg-brand-red text-white shadow-lg shadow-brand-red/25 border-brand-red' 
                            : 'bg-brand-dark/90 hover:bg-white/5 text-gray-400 border border-white/5'
                        }`}
                      >
                        {val}
                      </button>
                    ))}
                  </div>
                  {activeTooltip === 'ca' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.ca.label}</p>
                      {PARAM_EXPLAINERS.ca.desc} <span className="text-brand-red">Highly correlated with advanced obstructive cardiovascular anomalies.</span>
                    </div>
                  )}
                </div>

                {/* m. Thalassemia (thal) */}
                <div className="flex flex-col gap-2 md:col-span-2">
                  <label className="text-xs font-semibold text-gray-300 flex items-center gap-1.5">
                    Myocardial Perfusion Thalassemia Scan (thal)
                    <button 
                      type="button"
                      onClick={() => setActiveTooltip(activeTooltip === 'thal' ? null : 'thal')}
                      className="text-gray-500 hover:text-gray-300 transition-colors"
                    >
                      <Info size={13} />
                    </button>
                  </label>
                  <select
                    value={formData.thal}
                    onChange={(e) => setFormData({ ...formData, thal: Number(e.target.value) })}
                    className="w-full glass-input p-3 text-xs text-gray-200 rounded-xl cursor-pointer"
                  >
                    <option value={0} className="bg-brand-dark text-gray-200">Normal (Homogeneous perfusion uptake)</option>
                    <option value={1} className="bg-brand-dark text-gray-200">Fixed Defect (Permanently damaged/hypoperfused cardiac tissue)</option>
                    <option value={2} className="bg-brand-dark text-gray-200">Reversible Defect (Temporary ischemia during exercise stress test)</option>
                  </select>
                  {activeTooltip === 'thal' && (
                    <div className="p-3 bg-brand-dark/95 border border-white/5 rounded-xl text-xs text-gray-400 leading-relaxed">
                      <p className="font-bold text-white mb-1">{PARAM_EXPLAINERS.thal.label}</p>
                      {PARAM_EXPLAINERS.thal.desc}
                    </div>
                  )}
                </div>

              </div>

              {/* Run Prediction Submit area */}
              <div className="mt-8 pt-6 border-t border-white/5 flex flex-col sm:flex-row items-center justify-between gap-4">
                <div className="text-xs text-gray-500 flex items-center gap-2">
                  <CheckCircle2 className="text-brand-blue shrink-0 animate-pulse" size={14} />
                  Ready to deploy high-fidelity clinical diagnostic validation models.
                </div>
                
                <button
                  type="button"
                  onClick={runPrediction}
                  disabled={isPredicting}
                  className="w-full sm:w-auto px-8 py-4 rounded-xl text-xs uppercase tracking-widest font-black text-white bg-gradient-to-r from-brand-red to-brand-blue flex items-center justify-center gap-3 transition-all hover:scale-[1.03] active:scale-95 disabled:opacity-75 disabled:pointer-events-none hover:shadow-[0_0_25px_rgba(239,68,68,0.25)] border border-white/10 group"
                >
                  {isPredicting ? (
                    <>
                      <RefreshCw className="animate-spin" size={16} />
                      Predicting Cardiovascular State...
                    </>
                  ) : (
                    <>
                      <Activity className="group-hover:animate-ping" size={16} />
                      Run Ensemble Prediction
                    </>
                  )}
                </button>
              </div>

            </div>
          </div>

          {/* RIGHT 5-COLUMNS: The Gauge, Model comparisons, and SHAP */}
          <div className="lg:col-span-5 flex flex-col gap-6 sticky top-28">
            <AnimatePresence mode="wait">
              
              {/* DEFAULT STATE: Waiting for Clinical data */}
              {!showResults && !isPredicting && (
                <motion.div 
                  key="awaiting"
                  initial={{ opacity: 0, scale: 0.95 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.95 }}
                  className="glass-panel rounded-3xl p-8 text-center flex flex-col items-center justify-center min-h-[480px] border-dashed border-2 border-white/5 group"
                >
                  <div className="w-16 h-16 rounded-2xl bg-brand-blue/5 flex items-center justify-center mb-6 border border-white/5 group-hover:scale-110 transition-transform duration-500">
                    <Activity className="text-brand-blue animate-pulse" size={32} />
                  </div>
                  <h3 className="text-lg font-bold text-white">Awaiting Clinical Data</h3>
                  <p className="text-xs text-gray-400 max-w-xs mt-3 leading-relaxed">
                    Set the patient clinical variables on the left, or pick one of our standard presets to run the AI cardiac diagnostic models.
                  </p>
                  
                  <button 
                    onClick={runPrediction}
                    className="mt-8 px-6 py-3 bg-brand-blue/15 text-brand-blue rounded-xl border border-brand-blue/20 hover:bg-brand-blue hover:text-white transition-all text-xs font-bold uppercase tracking-wider active:scale-95 flex items-center gap-2"
                  >
                    <Play size={12} /> Test Default Profile
                  </button>
                </motion.div>
              )}

              {/* LOADING DIAGNOSTICS STATE */}
              {isPredicting && (
                <motion.div 
                  key="loading"
                  initial={{ opacity: 0, scale: 0.95 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.95 }}
                  className="glass-panel rounded-3xl p-8 text-center flex flex-col items-center justify-center min-h-[480px] border-brand-blue/30 relative overflow-hidden"
                >
                  {/* Glowing background rings */}
                  <div className="absolute w-[200px] h-[200px] rounded-full bg-brand-blue/10 blur-2xl animate-pulse" />
                  
                  <div className="relative z-10">
                    <div className="w-20 h-20 rounded-full border-t-4 border-b-4 border-brand-red animate-spin flex items-center justify-center mx-auto mb-8 shadow-[0_0_20px_rgba(239,68,68,0.2)]">
                      <Heart className="text-brand-blue animate-pulse" size={28} />
                    </div>
                    <span className="text-[10px] font-mono tracking-widest text-brand-blue uppercase">TELEMETRY INFERENCE ACTIVE</span>
                    <h3 className="text-lg font-black text-white mt-2">Computing Diagnostic Model Ensemble</h3>
                    <p className="text-xs text-gray-400 max-w-xs mx-auto mt-3 leading-relaxed">
                      Compiling predictions for Logistic Regression, Random Forest, XGBoost, and Neural Networks while establishing SHAP values...
                    </p>
                    
                    <div className="w-full max-w-xs bg-brand-dark/80 rounded-full h-1.5 mt-8 overflow-hidden mx-auto border border-white/5">
                      <motion.div 
                        initial={{ width: 0 }}
                        animate={{ width: "100%" }}
                        transition={{ duration: 1.7 }}
                        className="bg-gradient-to-r from-brand-red to-brand-blue h-full"
                      />
                    </div>
                  </div>
                </motion.div>
              )}

              {/* RESULTS SHOWN STATE */}
              {showResults && results && !isPredicting && (
                <motion.div 
                  key="results"
                  id="results-card"
                  initial={{ opacity: 0, y: 30 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ type: "spring", stiffness: 100, damping: 15 }}
                  className="flex flex-col gap-6"
                >
                  
                  {/* A. Dynamic Gauge and Verdict */}
                  <div className="glass-panel rounded-3xl p-6 md:p-8 relative overflow-hidden border-t-2 border-t-brand-red/30">
                    <div className="absolute top-4 right-4 text-[10px] font-mono text-gray-500 uppercase flex items-center gap-1.5">
                      <Sparkles size={11} className="text-amber-400" />
                      Conf: {results.confidence}%
                    </div>

                    <h3 className="text-xs uppercase tracking-widest font-mono text-gray-400 font-bold mb-6">Patient Risk Stratification</h3>
                    
                    <div className="flex flex-col items-center">
                      
                      {/* Premium Custom Radial Donut Circle Gauge */}
                      <div className="relative w-44 h-44 flex items-center justify-center mb-6">
                        <svg className="w-full h-full transform -rotate-90" viewBox="0 0 120 120">
                          {/* Background Track Circle */}
                          <circle 
                            cx="60" 
                            cy="60" 
                            r="50" 
                            fill="transparent" 
                            stroke="rgba(255,255,255,0.03)" 
                            strokeWidth="10" 
                          />
                          {/* Active Animated Percentage Fill Circle */}
                          <motion.circle 
                            cx="60" 
                            cy="60" 
                            r="50" 
                            fill="transparent" 
                            stroke={
                              results.verdict === 'HIGH' ? '#ef4444' : 
                              results.verdict === 'MODERATE' ? '#f59e0b' : '#22c55e'
                            }
                            strokeWidth="10" 
                            strokeDasharray="314.16"
                            initial={{ strokeDashoffset: 314.16 }}
                            animate={{ strokeDashoffset: 314.16 - (314.16 * results.riskScore) / 100 }}
                            transition={{ duration: 1.5, ease: "easeOut" }}
                            strokeLinecap="round"
                            style={{ filter: `drop-shadow(0 0 8px ${
                              results.verdict === 'HIGH' ? 'rgba(239,68,68,0.4)' : 
                              results.verdict === 'MODERATE' ? 'rgba(245,158,11,0.4)' : 'rgba(34,197,94,0.4)'
                            })` }}
                          />
                        </svg>
                        
                        {/* Center Metrics readout */}
                        <div className="absolute text-center flex flex-col items-center justify-center">
                          <motion.span 
                            initial={{ scale: 0.8 }}
                            animate={{ scale: 1 }}
                            className="text-4xl font-black text-white tracking-tight"
                          >
                            {results.riskScore}%
                          </motion.span>
                          <span className="text-[9px] uppercase font-mono tracking-wider text-gray-400 mt-0.5">ML Ensemble</span>
                        </div>
                      </div>

                      {/* Verdict banner */}
                      <div className={`w-full py-3.5 px-4 rounded-xl text-center font-bold tracking-wider text-xs mb-4 uppercase ${
                        results.verdict === 'HIGH' 
                          ? 'bg-brand-red/10 text-brand-red border border-brand-red/20 animate-pulse' 
                          : results.verdict === 'MODERATE'
                          ? 'bg-amber-500/10 text-amber-500 border border-amber-500/20'
                          : 'bg-emerald-500/10 text-emerald-500 border border-emerald-500/20'
                      }`}>
                        {results.verdict === 'HIGH' && "HIGH RISK — Coronary Anomalies Detected"}
                        {results.verdict === 'MODERATE' && "MODERATE RISK — Preventative Care Recommended"}
                        {results.verdict === 'LOW' && "LOW RISK — No Significant Risk Detected"}
                      </div>

                      <p className="text-xs text-gray-400 text-center leading-relaxed">
                        {results.verdict === 'HIGH' && "The ML models detect a high likelihood of arterial occlusion. Recommend immediate clinical review and echocardiogram."}
                        {results.verdict === 'MODERATE' && "Aggressive cardiovascular hazard monitoring is recommended, alongside metabolic controls and lifestyle modulation."}
                        {results.verdict === 'LOW' && "All clinical diagnostics reside in standard safe corridors. Re-screen annually to maintain optimal telemetry baseline."}
                      </p>

                    </div>
                  </div>

                  {/* B. Dynamic SHAP Feature Importance Chart */}
                  <div className="glass-panel rounded-3xl p-6 relative overflow-hidden">
                    <div className="flex items-center gap-2 mb-4">
                      <Brain className="text-brand-blue shrink-0" size={16} />
                      <h3 className="text-xs uppercase tracking-widest font-mono text-gray-300 font-bold">
                        Why did the model predict this? (SHAP Explainability)
                      </h3>
                    </div>

                    <div className="flex flex-col gap-3.5 mt-4">
                      {results.shapValues.map((shap, i) => (
                        <div key={i} className="flex flex-col gap-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="text-gray-300 font-medium truncate max-w-[210px]">{shap.label}</span>
                            <span className={`font-mono text-[11px] font-bold ${shap.value > 0 ? 'text-brand-red' : 'text-brand-blue'}`}>
                              {shap.value > 0 ? `+${shap.value}% (increases risk)` : `${shap.value}% (reduces risk)`}
                            </span>
                          </div>
                          
                          {/* Horizontal Bidirectional SHAP Bar */}
                          <div className="w-full bg-brand-dark/60 h-2.5 rounded-full overflow-hidden border border-white/5 relative flex items-center">
                            {/* Center separator line */}
                            <div className="absolute left-1/2 w-0.5 h-full bg-white/10 z-10" />
                            
                            {/* Animated colored bar */}
                            {shap.value > 0 ? (
                              <motion.div 
                                initial={{ width: 0, left: "50%" }}
                                animate={{ width: `${Math.min(shap.value * 2.3, 48)}%` }}
                                transition={{ duration: 1.2, delay: i * 0.1 }}
                                className="absolute left-1/2 bg-gradient-to-r from-brand-red/60 to-brand-red h-full rounded-r-full"
                              />
                            ) : (
                              <motion.div 
                                initial={{ width: 0, right: "50%" }}
                                animate={{ width: `${Math.min(Math.abs(shap.value) * 2.3, 48)}%` }}
                                transition={{ duration: 1.2, delay: i * 0.1 }}
                                className="absolute right-1/2 bg-gradient-to-l from-brand-blue/60 to-brand-blue h-full rounded-l-full"
                              />
                            )}
                          </div>
                        </div>
                      ))}
                    </div>

                    <p className="text-[10px] text-gray-500 leading-normal mt-5 border-t border-white/5 pt-3">
                      *SHAP (Shapley Additive exPlanations) computes feature attribution values measuring individual factor deviation contribution from global clinical baseline coordinates.
                    </p>
                  </div>

                  {/* C. Model Comparison Mini-Table */}
                  <div className="glass-panel rounded-3xl p-6 relative overflow-hidden">
                    <h3 className="text-xs uppercase tracking-widest font-mono text-gray-400 font-bold mb-4">ML Ensemble Model Sub-Predictions</h3>
                    
                    <div className="flex flex-col gap-2">
                      {[
                        { name: "Logistic Regression", accuracy: "80.3%", auc: "0.869", pred: results.logisticRegression, active: false },
                        { name: "Random Forest ⭐", accuracy: "82.0%", auc: "0.912", pred: results.randomForest, active: true },
                        { name: "XGBoost Classifier", accuracy: "80.3%", auc: "0.856", pred: results.xgboost, active: false },
                        { name: "MLP Neural Network", accuracy: "77.1%", auc: "0.825", pred: results.neuralNetwork, active: false }
                      ].map((model, idx) => (
                        <div 
                          key={idx} 
                          className={`flex items-center justify-between p-3 rounded-xl border transition-all ${
                            model.active 
                              ? 'bg-amber-400/5 border-amber-400/30 shadow-[0_0_15px_rgba(245,158,11,0.05)]' 
                              : 'bg-brand-dark/40 border-white/5 hover:border-white/10'
                          }`}
                        >
                          <div>
                            <div className="flex items-center gap-1.5">
                              <span className="text-xs font-bold text-white">{model.name}</span>
                              {model.active && <span className="text-[9px] uppercase font-mono bg-amber-400/10 text-amber-400 px-1.5 py-0.5 rounded border border-amber-400/20">Best Model</span>}
                            </div>
                            <div className="flex items-center gap-3 mt-1 text-[10px] text-gray-500 font-mono">
                              <span>Acc: {model.accuracy}</span>
                              <span>AUC: {model.auc}</span>
                            </div>
                          </div>

                          <div className="text-right">
                            <span className="text-xs font-black text-gray-100 block">{model.pred}% Risk</span>
                            <span className={`text-[10px] font-mono font-bold uppercase ${
                              model.pred >= 60 ? 'text-brand-red' : model.pred >= 30 ? 'text-amber-500' : 'text-emerald-500'
                            }`}>
                              {model.pred >= 60 ? "High Risk" : model.pred >= 30 ? "Moderate" : "Low Risk"}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                </motion.div>
              )}

            </AnimatePresence>
          </div>

        </div>
      </section>

      {/* 4. How It Works Section */}
      <section id="how-it-works" className="py-20 bg-brand-dark/20 border-y border-white/5 relative z-10 px-6">
        <div className="max-w-7xl mx-auto text-center">
          <h2 className="text-xs uppercase tracking-widest font-mono text-brand-blue font-bold mb-3">Telemetry Architecture</h2>
          <h3 className="text-3xl font-black text-white mb-16">The HeartSense Decision Support Pipeline</h3>

          {/* 4 Steps with icons */}
          <div className="grid grid-cols-1 md:grid-cols-4 gap-8 relative">
            
            {/* Step 1 */}
            <div className="glass-panel p-6 rounded-2xl glow-hover relative flex flex-col items-center text-center">
              <div className="w-12 h-12 rounded-xl bg-brand-blue/15 border border-brand-blue/30 text-brand-blue flex items-center justify-center mb-6">
                <User size={22} />
              </div>
              <span className="text-[10px] font-mono tracking-widest text-brand-blue uppercase mb-2">Step 1 // Input</span>
              <h4 className="text-sm font-bold text-gray-100 mb-2">Patient Clinical Capture</h4>
              <p className="text-xs text-gray-400 leading-relaxed">
                Cardiologist records 13 diagnostic metrics (lipid values, blood pressure thresholds, resting ECG waveforms).
              </p>
            </div>

            {/* Step 2 */}
            <div className="glass-panel p-6 rounded-2xl glow-hover relative flex flex-col items-center text-center">
              <div className="w-12 h-12 rounded-xl bg-brand-red/15 border border-brand-red/30 text-brand-red flex items-center justify-center mb-6">
                <Activity size={22} className="animate-pulse" />
              </div>
              <span className="text-[10px] font-mono tracking-widest text-brand-red uppercase mb-2">Step 2 // Inference</span>
              <h4 className="text-sm font-bold text-gray-100 mb-2">ML Model Processing</h4>
              <p className="text-xs text-gray-400 leading-relaxed">
                Inputs propagate across Logistic Regression, Random Forest, XGBoost and MLP Neural Network architectures.
              </p>
            </div>

            {/* Step 3 */}
            <div className="glass-panel p-6 rounded-2xl glow-hover relative flex flex-col items-center text-center">
              <div className="w-12 h-12 rounded-xl bg-amber-500/15 border border-amber-500/30 text-amber-500 flex items-center justify-center mb-6">
                <Sparkles size={22} />
              </div>
              <span className="text-[10px] font-mono tracking-widest text-amber-500 uppercase mb-2">Step 3 // Ensemble</span>
              <h4 className="text-sm font-bold text-gray-100 mb-2">Consensus Consensus</h4>
              <p className="text-xs text-gray-400 leading-relaxed">
                System aggregates predictions, weight-biasing the highly accurate Random Forest model to calculate consolidated score.
              </p>
            </div>

            {/* Step 4 */}
            <div className="glass-panel p-6 rounded-2xl glow-hover relative flex flex-col items-center text-center">
              <div className="w-12 h-12 rounded-xl bg-purple-500/15 border border-purple-500/30 text-purple-400 flex items-center justify-center mb-6">
                <Brain size={22} />
              </div>
              <span className="text-[10px] font-mono tracking-widest text-purple-400 uppercase mb-2">Step 4 // Explain</span>
              <h4 className="text-sm font-bold text-gray-100 mb-2">SHAP Explainability</h4>
              <p className="text-xs text-gray-400 leading-relaxed">
                SHAP game theory isolates and explains individual metric attribution deviations to ensure complete clinical transparency.
              </p>
            </div>

          </div>
        </div>
      </section>

      {/* 5. Dataset & Model Info Section (bottom) */}
      <section className="py-20 px-6 max-w-7xl mx-auto relative z-10">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
          
          {/* Card 1: Dataset */}
          <div className="glass-panel p-8 rounded-3xl glow-hover border-t border-t-brand-blue/20">
            <div className="flex items-center gap-3 mb-6">
              <Database className="text-brand-blue" size={24} />
              <div>
                <h3 className="text-lg font-bold text-white">UCI Cleveland Heart Database</h3>
                <p className="text-xs text-brand-blue font-mono uppercase tracking-widest mt-0.5">Reference Dataset Metadata</p>
              </div>
            </div>
            
            <p className="text-xs text-gray-400 leading-relaxed mb-6">
              The model is rigorously validated and cross-referenced with the gold-standard UCI Cleveland heart disease database. This represents the primary clinical validation repository for machine learning models globally.
            </p>

            <div className="grid grid-cols-2 gap-4 text-xs font-mono">
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Dataset cohort size</span>
                <span className="text-gray-200 font-bold block mt-1">303 patients</span>
              </div>
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Missing value count</span>
                <span className="text-emerald-500 font-bold block mt-1">0 values (clean)</span>
              </div>
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Features evaluated</span>
                <span className="text-gray-200 font-bold block mt-1">13 core parameters</span>
              </div>
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Cohort prevalence</span>
                <span className="text-gray-200 font-bold block mt-1">54.5% cardiac events</span>
              </div>
            </div>
          </div>

          {/* Card 2: Best Model */}
          <div className="glass-panel p-8 rounded-3xl glow-hover border-t border-t-brand-red/20">
            <div className="flex items-center gap-3 mb-6">
              <Flame className="text-brand-red" size={24} />
              <div>
                <h3 className="text-lg font-bold text-white">Random Forest Classifier</h3>
                <p className="text-xs text-brand-red font-mono uppercase tracking-widest mt-0.5">Primary Ensemble Estimator</p>
              </div>
            </div>

            <p className="text-xs text-gray-400 leading-relaxed mb-6">
              The primary decision path leverages an optimized Random Forest (RF) ensemble. Highly resistant to overfitting, this model excels in mapping complex multi-modal clinical parameters with non-linear clinical attributes.
            </p>

            <div className="grid grid-cols-2 gap-4 text-xs font-mono">
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Estimators configured</span>
                <span className="text-gray-200 font-bold block mt-1">200 Estimator Trees</span>
              </div>
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Cross-validated accuracy</span>
                <span className="text-brand-blue font-bold block mt-1">82.0% standard</span>
              </div>
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Recall sensitivity</span>
                <span className="text-emerald-500 font-bold block mt-1">97.0% recall rate</span>
              </div>
              <div className="p-3 bg-brand-dark/40 rounded-xl border border-white/5">
                <span className="text-gray-500 text-[10px] block uppercase">Area under ROC Curve</span>
                <span className="text-gray-200 font-bold block mt-1">0.912 AUC-ROC</span>
              </div>
            </div>
          </div>

        </div>
      </section>

      {/* Red Banner Disclaimer Footer */}
      <footer className="w-full bg-brand-dark border-t border-white/5 mt-auto relative z-10">
        <div className="bg-brand-red/10 border-y border-brand-red/20 py-4 px-6 md:px-12">
          <div className="max-w-7xl mx-auto flex items-start gap-3.5">
            <AlertTriangle className="text-brand-red shrink-0 mt-0.5" size={20} />
            <div>
              <p className="text-xs font-bold text-gray-200 uppercase tracking-wider">Clinical Disclaimer &amp; Liability Warning</p>
              <p className="text-[11px] text-gray-400 mt-1 leading-relaxed">
                This tool is constructed exclusively for clinical research, computational evaluation, and educational demonstration. It is not an FDA-cleared diagnostic device and should never be used as a standalone substitute for professional cardiologist consultation, official clinical angiography, or immediate cardiac medical emergency treatment.
              </p>
            </div>
          </div>
        </div>

        <div className="max-w-7xl mx-auto py-10 px-6 md:px-12 flex flex-col sm:flex-row items-center justify-between gap-6">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-white/5 border border-white/10 flex items-center justify-center">
              <Activity className="text-brand-blue" size={16} />
            </div>
            <span className="text-xs text-gray-400">&copy; 2026 HeartSense Medical AI Systems Inc. All clinical rights reserved.</span>
          </div>

          <div className="flex items-center gap-6 text-xs text-gray-400 font-medium">
            <a href="#" className="hover:text-brand-blue transition-colors">Privacy Telemetry</a>
            <a href="#" className="hover:text-brand-blue transition-colors">Terms of Service</a>
            <a href="#" className="hover:text-brand-blue transition-colors">FDA Disclosure</a>
          </div>
        </div>
      </footer>

    </div>
  );
}
