import React from 'react';

const PreprocessingPreview = ({ grid }) => {
  const hasGrid = grid && grid.length === 28 && grid[0].length === 28;

  return (
    <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
      <h3 className="panel-title">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
          <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
          <line x1="9" y1="3" x2="9" y2="21"></line>
          <line x1="15" y1="3" x2="15" y2="21"></line>
          <line x1="3" y1="9" x2="21" y2="9"></line>
          <line x1="3" y1="15" x2="21" y2="15"></line>
        </svg>
        Neural Net View
        <span>28 × 28 Pixels</span>
      </h3>
      
      {hasGrid ? (
        <div className="preprocessing-container" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem' }}>
          <div className="preprocessing-grid">
            {grid.map((row, y) =>
              row.map((val, x) => {
                // Calculate color: interpolating from black (0.0) to bright cyan/white (1.0)
                const opacity = val;
                const cellStyle = {
                  backgroundColor: `rgba(0, 229, 255, ${opacity})`,
                  boxShadow: opacity > 0.4 ? `0 0 8px rgba(0, 229, 255, ${opacity * 0.4})` : 'none'
                };
                
                return (
                  <div
                    key={`${y}-${x}`}
                    className="pixel-cell"
                    style={cellStyle}
                    title={`Pixel (${x}, ${y}): ${(val * 255).toFixed(0)} / 255`}
                  />
                );
              })
            )}
          </div>
          <div style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', fontStyle: 'italic', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
            <span style={{ display: 'inline-block', width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--accent-cyan)' }}></span>
            Hover over pixels to inspect grayscale value (0 - 255)
          </div>
        </div>
      ) : (
        <div className="no-preprocessed">
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path>
          </svg>
          <p style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: '0.25rem' }}>Waiting for Input</p>
          <p style={{ fontSize: '0.8rem' }}>Draw a digit on the canvas or upload an image to see the neural network's $28 \times 28$ binarized receptive grid.</p>
        </div>
      )}
    </div>
  );
};

export default PreprocessingPreview;
