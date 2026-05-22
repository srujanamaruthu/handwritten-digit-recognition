import React, { useState, useEffect, useRef } from 'react';
import Canvas from './components/Canvas';
import PreprocessingPreview from './components/PreprocessingPreview';
import ConfidenceChart from './components/ConfidenceChart';
import NetworkVisualizer from './components/NetworkVisualizer';

const API_BASE = 'http://127.0.0.1:8000';

function App() {
  const [activeTab, setActiveTab] = useState('interactive');
  const [isOnline, setIsOnline] = useState(false);
  const [modelInfo, setModelInfo] = useState(null);
  
  // Prediction states
  const [canvasPrediction, setCanvasPrediction] = useState(null);
  const [uploadPrediction, setUploadPrediction] = useState(null);
  
  // Image Upload states
  const [selectedFile, setSelectedFile] = useState(null);
  const [filePreviewUrl, setFilePreviewUrl] = useState(null);
  
  // Model Training states
  const [trainConfig, setTrainConfig] = useState({
    model_type: 'mlp',
    epochs: 10,
    batch_size: 64,
    lr: 0.001
  });
  const [trainingState, setTrainingState] = useState({
    is_training: false,
    model_type: null,
    progress: 0.0,
    current_epoch: 0,
    total_epochs: 0,
    logs: []
  });
  
  // Visual sub-view toggles inside prediction card
  const [visualView, setVisualView] = useState('grid'); // 'grid' or 'synapse'
  const [activeModelView, setActiveModelView] = useState('mlp'); // 'mlp' or 'cnn'

  const canvasRef = useRef(null);
  const logTerminalRef = useRef(null);

  // 1. Initial and Periodic Health Check / Info polling
  useEffect(() => {
    const fetchInfo = async () => {
      try {
        const res = await fetch(`${API_BASE}/info`);
        if (res.ok) {
          const data = await res.json();
          setModelInfo(data);
          setIsOnline(true);
          
          // If training is active, update local training state
          if (data.training_state) {
            setTrainingState(data.training_state);
          }
        }
      } catch (err) {
        setIsOnline(false);
        console.error("Backend offline. Retrying...");
      }
    };

    fetchInfo();
    const interval = setInterval(fetchInfo, 5000);
    return () => clearInterval(interval);
  }, []);

  // 2. Training progress polling (active only during training)
  useEffect(() => {
    if (!trainingState.is_training) return;

    const pollTrainingStatus = async () => {
      try {
        const res = await fetch(`${API_BASE}/train/status`);
        if (res.ok) {
          const data = await res.json();
          setTrainingState(data);
          
          // Auto-scroll the terminal logs to bottom
          if (logTerminalRef.current) {
            logTerminalRef.current.scrollTop = logTerminalRef.current.scrollHeight;
          }
          
          // If training just finished, reload backend models
          if (!data.is_training && data.progress === 100) {
            // Trigger API refresh
            const resInfo = await fetch(`${API_BASE}/info`);
            if (resInfo.ok) setModelInfo(await resInfo.json());
          }
        }
      } catch (err) {
        console.error("Error polling training status:", err);
      }
    };

    const interval = setInterval(pollTrainingStatus, 1000);
    return () => clearInterval(interval);
  }, [trainingState.is_training]);

  // 3. Real-time canvas drawing API trigger
  const handleCanvasDraw = async (base64Img) => {
    if (!isOnline) return;
    try {
      const res = await fetch(`${API_BASE}/predict/canvas`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64Img })
      });
      if (res.ok) {
        const data = await res.json();
        setCanvasPrediction(data);
        
        // Auto toggle active model visualization view if one is loaded
        if (data.cnn.available && activeModelView !== 'cnn') {
          // Keep preference or let MLP be default
        }
      }
    } catch (err) {
      console.error("Failed to fetch canvas prediction:", err);
    }
  };

  const handleCanvasClear = () => {
    setCanvasPrediction(null);
  };

  // 4. Custom file upload trigger
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setSelectedFile(file);
    setFilePreviewUrl(URL.createObjectURL(file));
    setUploadPrediction(null);
  };

  const triggerUploadInference = async () => {
    if (!selectedFile || !isOnline) return;

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const res = await fetch(`${API_BASE}/predict/file`, {
        method: 'POST',
        body: formData
      });
      if (res.ok) {
        const data = await res.json();
        setUploadPrediction(data);
      }
    } catch (err) {
      console.error("Failed to fetch file prediction:", err);
    }
  };

  // 5. Submit training command
  const startTrainingRun = async (e) => {
    e.preventDefault();
    if (!isOnline || trainingState.is_training) return;

    try {
      const res = await fetch(`${API_BASE}/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(trainConfig)
      });
      if (res.ok) {
        setTrainingState(prev => ({
          ...prev,
          is_training: true,
          progress: 0.0,
          logs: ["Initiating backend training thread..."]
        }));
      }
    } catch (err) {
      console.error("Failed to start training run:", err);
    }
  };

  // Select which predictions/probabilities to inspect based on active tab and model choice
  const activePredData = activeTab === 'interactive' ? canvasPrediction : uploadPrediction;
  const activeModelDetails = activePredData ? activePredData[activeModelView] : null;

  return (
    <div className="app-container">
      <header>
        <div className="brand">
          <h1>
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" style={{ filter: 'drop-shadow(0 0 8px var(--accent-cyan-glow))' }}>
              <path d="M12 3h7a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-7m-4-18H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h3"></path>
              <path d="M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z"></path>
            </svg>
            DigitNeural
          </h1>
          <p>Handwritten Digit Recognition with <span>Dual Neural Architectures</span></p>
        </div>
        <div className="status-badge">
          <span className={`status-dot ${isOnline ? (trainingState.is_training ? 'training' : 'online') : ''}`} />
          {isOnline ? (trainingState.is_training ? 'Model Training Active' : 'Backend Connected') : 'Offline - Start Server'}
        </div>
      </header>

      {/* Primary Tab Navigation */}
      <div className="tabs-container">
        <button 
          className={`tab-btn ${activeTab === 'interactive' ? 'active' : ''}`}
          onClick={() => setActiveTab('interactive')}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 20h9"></path>
            <path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"></path>
          </svg>
          Canvas Workspace
        </button>
        <button 
          className={`tab-btn ${activeTab === 'upload' ? 'active' : ''}`}
          onClick={() => setActiveTab('upload')}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
            <polyline points="17 8 12 3 7 8"></polyline>
            <line x1="12" y1="3" x2="12" y2="15"></line>
          </svg>
          Image File Upload
        </button>
        <button 
          className={`tab-btn ${activeTab === 'training' ? 'active' : ''}`}
          onClick={() => setActiveTab('training')}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
            <rect x="2" y="3" width="20" height="14" rx="2" ry="2"></rect>
            <line x1="8" y1="21" x2="16" y2="21"></line>
            <line x1="12" y1="17" x2="12" y2="21"></line>
          </svg>
          Training Dashboard
        </button>
      </div>

      {/* Main Workspace Tabs */}
      {activeTab === 'interactive' && (
        <div className="main-grid">
          {/* Left Column: Canvas + Prediction Box */}
          <div className="column-flex">
            <div className="glass-panel canvas-card">
              <h3 className="panel-title">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
                  <path d="M12 20h9"></path>
                  <path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"></path>
                </svg>
                Drawing Board
                <span>White Ink, Black Sheet</span>
              </h3>
              
              <Canvas
                ref={canvasRef}
                onDraw={handleCanvasDraw}
                onClear={handleCanvasClear}
              />
            </div>
            
            {/* Giant Big Prediction Panel */}
            <div className="glass-panel">
              <h3 className="panel-title">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
                  <circle cx="12" cy="12" r="10"></circle>
                  <line x1="12" y1="16" x2="12" y2="12"></line>
                  <line x1="12" y1="8" x2="12.01" y2="8"></line>
                </svg>
                Classification Output
              </h3>
              
              {activePredData ? (
                <div className="prediction-display-card">
                  {/* MLP prediction */}
                  <div className={`pred-box ${activeModelView === 'mlp' ? 'active' : ''}`} style={{ cursor: 'pointer' }} onClick={() => setActiveModelView('mlp')}>
                    <span className="pred-title" style={{ color: activeModelView === 'mlp' ? 'var(--accent-cyan)' : 'var(--text-secondary)' }}>
                      NumPy MLP {activeModelView === 'mlp' && '●'}
                    </span>
                    {activePredData.mlp.available ? (
                      <>
                        <span className="pred-value">{activePredData.mlp.prediction}</span>
                        <span className="pred-conf">{(activePredData.mlp.confidence * 100).toFixed(1)}% conf</span>
                      </>
                    ) : (
                      <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', padding: '1rem 0' }}>Not Trained</span>
                    )}
                  </div>
                  
                  <div className="pred-separator" />
                  
                  {/* CNN prediction */}
                  <div className={`pred-box ${activeModelView === 'cnn' ? 'active' : ''}`} style={{ cursor: 'pointer' }} onClick={() => setActiveModelView('cnn')}>
                    <span className="pred-title" style={{ color: activeModelView === 'cnn' ? 'var(--accent-green-solid)' : 'var(--text-secondary)' }}>
                      PyTorch CNN {activeModelView === 'cnn' && '●'}
                    </span>
                    {activePredData.cnn.available ? (
                      <>
                        <span className="pred-value cnn">{activePredData.cnn.prediction}</span>
                        <span className="pred-conf">{(activePredData.cnn.confidence * 100).toFixed(1)}% conf</span>
                      </>
                    ) : (
                      <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', padding: '1rem 0' }}>
                        {modelInfo?.pytorch_available ? 'Not Trained' : 'Not Loaded'}
                      </span>
                    )}
                  </div>
                </div>
              ) : (
                <div style={{ textAlign: 'center', color: 'var(--text-secondary)', padding: '2rem 1.5rem', fontStyle: 'italic', fontSize: '0.9rem' }}>
                  No drawing registered yet. Draw a digit above to analyze.
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Preprocessing / Synapse network + Probabilities */}
          <div className="column-flex">
            {/* Receptive visualizer panel */}
            <div className="glass-panel" style={{ paddingBottom: '0.5rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem' }}>
                <span className="panel-title" style={{ margin: 0 }}>Input Processing Analysis</span>
                <div className="tabs-container" style={{ margin: 0, padding: '0.15rem', borderRadius: '8px' }}>
                  <button 
                    className={`tab-btn ${visualView === 'grid' ? 'active' : ''}`} 
                    style={{ fontSize: '0.8rem', padding: '0.35rem 0.75rem', borderRadius: '6px' }}
                    onClick={() => setVisualView('grid')}
                  >
                    28x28 Grid
                  </button>
                  <button 
                    className={`tab-btn ${visualView === 'synapse' ? 'active' : ''}`}
                    style={{ fontSize: '0.8rem', padding: '0.35rem 0.75rem', borderRadius: '6px' }}
                    onClick={() => setVisualView('synapse')}
                  >
                    Synapse Graph
                  </button>
                </div>
              </div>
              
              {visualView === 'grid' ? (
                <PreprocessingPreview grid={activePredData?.preprocessed_grid} />
              ) : (
                <NetworkVisualizer 
                  probabilities={activeModelDetails?.probabilities} 
                  predictedDigit={activeModelDetails?.prediction}
                />
              )}
            </div>

            {/* Softmax Chart */}
            <ConfidenceChart 
              probabilities={activeModelDetails?.probabilities}
              title={`${activeModelView.toUpperCase()} Network Confidence`}
            />
          </div>
        </div>
      )}

      {activeTab === 'upload' && (
        <div className="main-grid">
          {/* Upload Left Card */}
          <div className="column-flex">
            <div className="glass-panel">
              <h3 className="panel-title">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
                  <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
                  <circle cx="8.5" cy="8.5" r="1.5"></circle>
                  <polyline points="21 15 16 10 5 21"></polyline>
                </svg>
                Image Custom Input
              </h3>
              
              <div 
                className="upload-area"
                onClick={() => document.getElementById('digit-image-picker').click()}
              >
                <svg className="upload-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                </svg>
                <h3>Choose a Handwritten Digit Photo</h3>
                <p>Supports PNG, JPG, JPEG. We auto-crop, auto-invert, and center the image!</p>
                <input 
                  type="file" 
                  id="digit-image-picker"
                  className="hidden-file-input"
                  accept="image/*"
                  onChange={handleFileChange}
                />
              </div>

              {filePreviewUrl && (
                <div className="upload-preview-container">
                  <div className="preview-box">
                    <p>Source Image</p>
                    <img src={filePreviewUrl} alt="Digit source" className="preview-img" />
                  </div>
                  <button 
                    className="btn btn-primary"
                    style={{ flex: 'none', padding: '0.85rem 2rem' }}
                    onClick={triggerUploadInference}
                    disabled={!isOnline}
                  >
                    Run Neural Analysis
                  </button>
                </div>
              )}
            </div>

            {/* Giant Big Prediction Panel */}
            <div className="glass-panel">
              <h3 className="panel-title">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
                  <circle cx="12" cy="12" r="10"></circle>
                  <line x1="12" y1="16" x2="12" y2="12"></line>
                  <line x1="12" y1="8" x2="12.01" y2="8"></line>
                </svg>
                Classification Output
              </h3>
              
              {activePredData ? (
                <div className="prediction-display-card">
                  <div className={`pred-box ${activeModelView === 'mlp' ? 'active' : ''}`} style={{ cursor: 'pointer' }} onClick={() => setActiveModelView('mlp')}>
                    <span className="pred-title" style={{ color: activeModelView === 'mlp' ? 'var(--accent-cyan)' : 'var(--text-secondary)' }}>
                      NumPy MLP {activeModelView === 'mlp' && '●'}
                    </span>
                    {activePredData.mlp.available ? (
                      <>
                        <span className="pred-value">{activePredData.mlp.prediction}</span>
                        <span className="pred-conf">{(activePredData.mlp.confidence * 100).toFixed(1)}% conf</span>
                      </>
                    ) : (
                      <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', padding: '1rem 0' }}>Not Trained</span>
                    )}
                  </div>
                  
                  <div className="pred-separator" />
                  
                  <div className={`pred-box ${activeModelView === 'cnn' ? 'active' : ''}`} style={{ cursor: 'pointer' }} onClick={() => setActiveModelView('cnn')}>
                    <span className="pred-title" style={{ color: activeModelView === 'cnn' ? 'var(--accent-green-solid)' : 'var(--text-secondary)' }}>
                      PyTorch CNN {activeModelView === 'cnn' && '●'}
                    </span>
                    {activePredData.cnn.available ? (
                      <>
                        <span className="pred-value cnn">{activePredData.cnn.prediction}</span>
                        <span className="pred-conf">{(activePredData.cnn.confidence * 100).toFixed(1)}% conf</span>
                      </>
                    ) : (
                      <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', padding: '1rem 0' }}>Not Loaded</span>
                    )}
                  </div>
                </div>
              ) : (
                <div style={{ textAlign: 'center', color: 'var(--text-secondary)', padding: '2rem 1.5rem', fontStyle: 'italic', fontSize: '0.9rem' }}>
                  No photo analyzed yet. Upload an image above.
                </div>
              )}
            </div>
          </div>

          {/* Upload Right Card */}
          <div className="column-flex">
            <div className="glass-panel" style={{ paddingBottom: '0.5rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem' }}>
                <span className="panel-title" style={{ margin: 0 }}>Input Processing Analysis</span>
                <div className="tabs-container" style={{ margin: 0, padding: '0.15rem', borderRadius: '8px' }}>
                  <button 
                    className={`tab-btn ${visualView === 'grid' ? 'active' : ''}`} 
                    style={{ fontSize: '0.8rem', padding: '0.35rem 0.75rem', borderRadius: '6px' }}
                    onClick={() => setVisualView('grid')}
                  >
                    28x28 Grid
                  </button>
                  <button 
                    className={`tab-btn ${visualView === 'synapse' ? 'active' : ''}`}
                    style={{ fontSize: '0.8rem', padding: '0.35rem 0.75rem', borderRadius: '6px' }}
                    onClick={() => setVisualView('synapse')}
                  >
                    Synapse Graph
                  </button>
                </div>
              </div>
              
              {visualView === 'grid' ? (
                <PreprocessingPreview grid={activePredData?.preprocessed_grid} />
              ) : (
                <NetworkVisualizer 
                  probabilities={activeModelDetails?.probabilities} 
                  predictedDigit={activeModelDetails?.prediction}
                />
              )}
            </div>

            <ConfidenceChart 
              probabilities={activeModelDetails?.probabilities}
              title={`${activeModelView.toUpperCase()} Network Confidence`}
            />
          </div>
        </div>
      )}

      {activeTab === 'training' && (
        <div className="glass-panel">
          <h3 className="panel-title" style={{ marginBottom: '2rem' }}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
              <rect x="2" y="3" width="20" height="14" rx="2" ry="2"></rect>
              <line x1="8" y1="21" x2="16" y2="21"></line>
              <line x1="12" y1="17" x2="12" y2="21"></line>
            </svg>
            Neural Network Training Dashboard
          </h3>
          
          <div className="training-dashboard">
            {/* Form settings */}
            <div>
              <form onSubmit={startTrainingRun}>
                <div className="form-group">
                  <label>Network Model</label>
                  <select 
                    className="form-control"
                    value={trainConfig.model_type}
                    onChange={(e) => setTrainConfig({...trainConfig, model_type: e.target.value})}
                    disabled={trainingState.is_training}
                  >
                    <option value="mlp">NumPy MLP (From Scratch)</option>
                    {modelInfo?.pytorch_available && (
                      <option value="cnn">PyTorch CNN (Convolutional)</option>
                    )}
                  </select>
                </div>
                
                <div className="form-group">
                  <label>Training Epochs</label>
                  <input 
                    type="number"
                    min="1"
                    max="100"
                    className="form-control"
                    value={trainConfig.epochs}
                    onChange={(e) => setTrainConfig({...trainConfig, epochs: parseInt(e.target.value) || 1})}
                    disabled={trainingState.is_training}
                  />
                </div>
                
                <div className="form-group">
                  <label>Batch Size</label>
                  <select 
                    className="form-control"
                    value={trainConfig.batch_size}
                    onChange={(e) => setTrainConfig({...trainConfig, batch_size: parseInt(e.target.value)})}
                    disabled={trainingState.is_training}
                  >
                    <option value="32">32</option>
                    <option value="64">64</option>
                    <option value="128">128</option>
                    <option value="256">256</option>
                  </select>
                </div>
                
                <div className="form-group">
                  <label>Learning Rate (α)</label>
                  <input 
                    type="number" 
                    step="0.0001"
                    min="0.0001"
                    max="0.1"
                    className="form-control"
                    value={trainConfig.lr}
                    onChange={(e) => setTrainConfig({...trainConfig, lr: parseFloat(e.target.value) || 0.001})}
                    disabled={trainingState.is_training}
                  />
                </div>
                
                <button 
                  type="submit"
                  className="btn btn-primary"
                  style={{ width: '100%', marginTop: '1rem', padding: '0.85rem' }}
                  disabled={!isOnline || trainingState.is_training}
                >
                  {trainingState.is_training ? 'Training Model...' : 'Initiate Model Training'}
                </button>
              </form>
              
              {trainingState.is_training && (
                <div className="progress-container">
                  <div className="progress-text">
                    <span>Optimizing Neurons...</span>
                    <span>{trainingState.progress.toFixed(0)}%</span>
                  </div>
                  <div className="progress-outer">
                    <div 
                      className="progress-inner" 
                      style={{ width: `${trainingState.progress}%` }}
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Terminal Outputs */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <p style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Cyberpunk Optimizer Terminal
              </p>
              <div className="terminal-logs" ref={logTerminalRef}>
                <div className="log-entry header">SYSTEM INITIATION - NEURAL BACKEND TERMINAL</div>
                <div className="log-entry">IP: 127.0.0.1:8000 | Status: {isOnline ? 'ONLINE' : 'OFFLINE'}</div>
                <div className="log-entry">---------------------------------------------------------</div>
                
                {trainingState.logs.length === 0 ? (
                  <div className="log-entry" style={{ color: 'var(--text-secondary)', fontStyle: 'italic' }}>
                    Idle. Waiting to spin up gradients...
                  </div>
                ) : (
                  trainingState.logs.map((log, index) => {
                    const isError = log.includes('ERROR') || log.includes('failed');
                    const isEpoch = log.includes('Epoch');
                    return (
                      <div 
                        key={index} 
                        className={`log-entry ${isError ? 'error' : ''} ${isEpoch ? 'header' : ''}`}
                      >
                        {isEpoch ? `> ${log}` : `  ${log}`}
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      <footer>
        <p>Developed with pure Python & NumPy, PyTorch CNN, FastAPI, and React.</p>
        <p>
          Status: <a href="file:///d:/handwritten%20digit%20recognitino" target="_blank" rel="noopener noreferrer">VS Code Local Workspace</a>
        </p>
      </footer>
    </div>
  );
}

export default App;
