import React, { useMemo } from 'react';

const NetworkVisualizer = ({ probabilities, predictedDigit }) => {
  const hasData = probabilities && probabilities.length === 10;
  
  // Design nodes for visual layers (simplified view for clean aesthetic)
  const layerSizes = {
    input: 8,
    hidden1: 6,
    hidden2: 5,
    output: 10
  };

  const svgWidth = 500;
  const svgHeight = 350;
  const paddingX = 40;
  const paddingY = 25;

  const nodes = useMemo(() => {
    const list = [];
    const cols = ['input', 'hidden1', 'hidden2', 'output'];
    const colWidth = (svgWidth - paddingX * 2) / (cols.length - 1);

    cols.forEach((colKey, colIdx) => {
      const size = layerSizes[colKey];
      const x = paddingX + colIdx * colWidth;
      const spacing = (svgHeight - paddingY * 2) / (size - 1 || 1);

      for (let i = 0; i < size; i++) {
        const y = paddingY + i * spacing;
        list.push({
          id: `${colKey}-${i}`,
          layer: colKey,
          index: i,
          x,
          y,
          label: colKey === 'output' ? `${i}` : null
        });
      }
    });

    return list;
  }, []);

  const links = useMemo(() => {
    const list = [];
    const layers = ['input', 'hidden1', 'hidden2', 'output'];

    for (let l = 0; l < layers.length - 1; l++) {
      const colSrc = layers[l];
      const colDst = layers[l + 1];
      const srcNodes = nodes.filter(n => n.layer === colSrc);
      const dstNodes = nodes.filter(n => n.layer === colDst);

      srcNodes.forEach((src) => {
        dstNodes.forEach((dst) => {
          list.push({
            id: `${src.id}->${dst.id}`,
            source: src,
            target: dst
          });
        });
      });
    }

    return list;
  }, [nodes]);

  // Determine which links should glow active based on predicted digit
  const activeLinkIds = useMemo(() => {
    if (!hasData || predictedDigit === null || predictedDigit === undefined) return new Set();
    const set = new Set();
    
    // We trace backward paths pointing towards the active output digit node
    const outputNodeId = `output-${predictedDigit}`;
    
    // Find all links connected to this output node
    const outputLinks = links.filter(l => l.target.id === outputNodeId);
    outputLinks.forEach(l => {
      set.add(l.id);
      
      // Select 2 random hidden2 nodes that "fire" to simulate activation flow
      const h2Id = l.source.id;
      const h2Links = links.filter(l2 => l2.target.id === h2Id);
      // Let's activate these links as well
      h2Links.slice(0, 2).forEach(l2 => {
        set.add(l2.id);
        
        // Similary activate some hidden1 links
        const h1Id = l2.source.id;
        const h1Links = links.filter(l3 => l3.target.id === h1Id);
        h1Links.slice(0, 2).forEach(l3 => {
          set.add(l3.id);
        });
      });
    });

    return set;
  }, [links, predictedDigit, hasData]);

  return (
    <div className="glass-panel">
      <h3 className="panel-title">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: 'var(--accent-cyan)' }}>
          <circle cx="18" cy="18" r="3"></circle>
          <circle cx="6" cy="6" r="3"></circle>
          <circle cx="18" cy="6" r="3"></circle>
          <circle cx="6" cy="18" r="3"></circle>
          <line x1="18" y1="8" x2="6" y2="16"></line>
          <line x1="8" y1="6" x2="16" y2="6"></line>
          <line x1="8" y1="18" x2="16" y2="18"></line>
        </svg>
        Neural Network Synapses
        <span>Feedforward Visualizer</span>
      </h3>
      
      <div style={{ position: 'relative', width: '100%', overflow: 'hidden' }}>
        <svg viewBox={`0 0 ${svgWidth} ${svgHeight}`} className="network-svg">
          {/* Defs for gradients and glow effects */}
          <defs>
            <linearGradient id="link-grad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="rgba(0, 229, 255, 0.15)" />
              <stop offset="100%" stopColor="rgba(16, 185, 129, 0.15)" />
            </linearGradient>
            <linearGradient id="active-link-grad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="var(--accent-cyan)" />
              <stop offset="100%" stopColor="var(--accent-green-solid)" />
            </linearGradient>
            <filter id="node-glow" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="4" result="blur" />
              <feComposite in="SourceGraphic" in2="blur" operator="over" />
            </filter>
          </defs>

          {/* Links (Weights) */}
          <g>
            {links.map((link) => {
              const isActive = activeLinkIds.has(link.id);
              
              return (
                <line
                  key={link.id}
                  x1={link.source.x}
                  y1={link.source.y}
                  x2={link.target.x}
                  y2={link.target.y}
                  className={`link ${isActive ? 'active' : ''}`}
                  stroke={isActive ? 'url(#active-link-grad)' : 'url(#link-grad)'}
                  strokeDasharray={isActive ? '4,4' : 'none'}
                />
              );
            })}
          </g>

          {/* Nodes (Neurons) */}
          <g>
            {nodes.map((node) => {
              const isOutput = node.layer === 'output';
              const activeOutput = isOutput && hasData && node.index === predictedDigit && probabilities[predictedDigit] > 0.05;
              
              // Calculate activation value for output nodes
              const nodeActivation = isOutput && hasData ? probabilities[node.index] : 0.0;
              
              // Define style based on type
              let fillColor = 'rgba(255,255,255,0.06)';
              let strokeColor = 'rgba(255, 255, 255, 0.15)';
              let r = 7;
              
              if (activeOutput) {
                fillColor = 'var(--accent-green-solid)';
                strokeColor = '#ffffff';
                r = 10;
              } else if (isOutput) {
                // Dimly light based on probability
                fillColor = `rgba(16, 185, 129, ${0.05 + nodeActivation * 0.5})`;
                strokeColor = `rgba(16, 185, 129, ${0.2 + nodeActivation * 0.8})`;
                r = 7 + nodeActivation * 2.5;
              } else {
                // Highlight input and hidden layers when drawing is active
                const isActiveLayer = activeLinkIds.size > 0;
                if (isActiveLayer) {
                  if (node.layer === 'input') {
                    fillColor = 'rgba(0, 229, 255, 0.3)';
                    strokeColor = 'rgba(0, 229, 255, 0.6)';
                  } else {
                    fillColor = 'rgba(168, 85, 247, 0.3)';
                    strokeColor = 'rgba(168, 85, 247, 0.6)';
                  }
                }
              }

              return (
                <g key={node.id}>
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={r}
                    fill={fillColor}
                    stroke={strokeColor}
                    className="node"
                    filter={activeOutput ? 'url(#node-glow)' : 'none'}
                  />
                  {/* Label for output neurons */}
                  {isOutput && (
                    <text
                      x={node.x + 15}
                      y={node.y + 4}
                      fill={activeOutput ? 'var(--accent-green-solid)' : 'var(--text-secondary)'}
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                      fontWeight={activeOutput ? 'bold' : 'normal'}
                      textAnchor="start"
                    >
                      {node.label}
                    </text>
                  )}
                  {node.layer === 'input' && node.index === 0 && (
                    <text
                      x={node.x - 12}
                      y={node.y - 12}
                      fill="var(--text-secondary)"
                      fontSize="9"
                      fontWeight="600"
                      textAnchor="middle"
                    >
                      INPUT
                    </text>
                  )}
                  {node.layer === 'output' && node.index === 0 && (
                    <text
                      x={node.x + 12}
                      y={node.y - 12}
                      fill="var(--text-secondary)"
                      fontSize="9"
                      fontWeight="600"
                      textAnchor="middle"
                    >
                      OUTPUT
                    </text>
                  )}
                </g>
              );
            })}
          </g>
        </svg>
      </div>
    </div>
  );
};

export default NetworkVisualizer;
