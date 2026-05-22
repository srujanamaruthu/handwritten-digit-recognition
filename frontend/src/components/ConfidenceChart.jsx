import React from 'react';

const ConfidenceChart = ({ probabilities, title }) => {
  const hasData = probabilities && probabilities.length === 10;
  const defaultProbabilities = Array(10).fill(0.0);
  const data = hasData ? probabilities : defaultProbabilities;
  
  // Find highest index
  const highestValueIndex = data.indexOf(Math.max(...data));
  const highestValue = data[highestValueIndex];

  return (
    <div className="glass-panel">
      <h3 className="panel-title">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
          <line x1="18" y1="20" x2="18" y2="10"></line>
          <line x1="12" y1="20" x2="12" y2="4"></line>
          <line x1="6" y1="20" x2="6" y2="14"></line>
        </svg>
        {title || 'Softmax Probabilities'}
        {hasData && highestValue > 0.05 && (
          <span>Digit {highestValueIndex} leads</span>
        )}
      </h3>
      
      <div className="confidence-container">
        {data.map((prob, idx) => {
          const isHighest = hasData && idx === highestValueIndex && highestValue > 0.05;
          const percentage = (prob * 100).toFixed(1);
          
          return (
            <div key={idx} className="confidence-row">
              <span className={`digit-label ${isHighest ? 'highest' : ''}`}>
                {idx}
              </span>
              <div className="progress-bar-container">
                <div 
                  className={`progress-bar-fill ${isHighest ? 'highest' : ''}`}
                  style={{ width: `${percentage}%` }}
                />
              </div>
              <span className={`percentage-text ${isHighest ? 'highest' : ''}`}>
                {percentage}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export default ConfidenceChart;
