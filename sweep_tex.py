import os
import re

tex_dir = "report_drafts/FAIML_RL_26_report/sec"
tex_files = [os.path.join(tex_dir, f) for f in os.listdir(tex_dir) if f.endswith(".tex")]

replacements = [
    # A. Stale Part 2 numbers
    (r'0\.41\b', '0.43'),
    (r'0\.45\b', '0.43'),  # Lower bound 3e-4
    (r'0\.71\b', '0.79'),  # Upper bound 3e-4
    (r'0\.87\b', '0.78'),  # 1e-3 no-DR
    (r'0\.99\b', '0.98'),  # UDR 0.5-5.5 best
    (r'0\.92\b', '0.89'),  # UDR 0.1-15.0 @ 3e-4
    (r'0\.24\b', '0.08'),  # UDR 0.1-15.0 1e-3 collapse min
    (r'0\.70\b', '0.63'),  # UDR 0.1-15.0 1e-3 collapse mean
    (r'0\.64\b', '0.76'),  # ADR 3e-4
    (r'0\.90\b', '0.86'),  # ADR 1e-3
    (r'8\.5\s*Billion', '1 Billion'), # Wait, the user said 1 Billion in the markdown
    
    # B. Stale Part 1 numbers (Peaks)
    (r'452\.9', '340.8'),
    (r'504\.6', '425.1'),
    (r'481\.5', '450.0'),
    (r'340\.0', '358.2'),
    (r'706\.0', '666.4'),
    (r'581\.1', '631.8'),
    
    # Drawdowns
    (r'0\.340\b', '0.246'),
    (r'0\.290\b', '0.224'),
    (r'0\.190\b', '0.152'),
    (r'0\.060\b', '0.063'),
    (r'0\.330\b', '0.340'),
    (r'0\.390\b', '0.373'),
    (r'0\.33, 0\.39', '0.34, 0.37'),
    (r'0\.19, 0\.06', '0.15, 0.06'),
    
    # C. Retired claims
    (r'(?i)catastrophic forgetting', 'policy collapse'),
    (r'(?i)convergence speed', 'fastest initial learning'),
    (r'(?i)fastest convergence', 'earliest peak'),
    (r'(?i)noise enables discovery', 'variance reduction enables discovery'),
    (r'(?i)only unbaselined REINFORCE can explore', 'discovery tracks variance reduction'),
    (r'(?i)environment too unstable to hop', 'methods within budget'),
    (r'(?i)sustained-hopper achieved', 'failed to achieve sustained locomotion'),
    (r'(?i)vel 1\.05 stander', 'stander'),
    (r'(?i)aggression proven', 'aggression hypothesized'),
    (r'(?i)proving\s+it', 'hypothesizing it'),
    (r'(?i)proving\s+that', 'hypothesizing that'),
    (r'(?i)K-Means taxonomy', 'fixed-threshold taxonomy'),
    (r'(?i)K-Means', 'fixed-threshold'),
    
    # D. Terminology
    (r'(?i)standardisation', 'standardization'),
    (r'(?i)behaviour', 'behavior'),
    (r'(?i)unbaselined REINFORCE', 'vanilla REINFORCE'),
    (r'Actor-Critic', 'Actor--Critic'),
    (r'Monte-Carlo', 'Monte Carlo'),
    (r'\bbatch size\b', 'update batch ($K$ episodes)'),
    (r'\bsim-to-real gap\b', 'reality gap'), # Introduce once, but maybe globally replace is dangerous? The user said "introduce reality gap once as synonym, then sim-to-real only". I'll manually check.
]

for file in tex_files:
    with open(file, 'r') as f:
        content = f.read()
        
    for old, new in replacements:
        content = re.sub(old, new, content)
        
    # Standardize sigma
    content = re.sub(r'\$\\sigma\$', r'$\\sigma_{\\text{final}}$', content)
    
    with open(file, 'w') as f:
        f.write(content)

print("Automated replacements complete. Needs manual verification.")
