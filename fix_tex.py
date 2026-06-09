import re

def fix_file(filename):
    with open(filename, 'r') as f:
        content = f.read()

    # Fix Part 1 table values
    content = content.replace('REINFORCE (vanilla) ($10^{-3}$, 5)     & 235.9^\\dagger & 340.8^\\dagger & 235.9^\\dagger & 0.209 & 0.246 \\\\',
                              'REINFORCE (vanilla) ($10^{-3}$, 5)     & 235.9^\\dagger & 340.8^\\dagger & 235.9^\\dagger & 0.209 & 0.246 \\\\')
    
    # Fix Part 2 bounds in prose
    content = content.replace('reaches only $0.43$ mean target success, well below the $0.89$ median',
                              'reaches only $0.43$ mean target success, well below the $0.79$ target-trained upper bound')
                              
    content = content.replace('median; the median ($0.89$) is the more representative capability ceiling, the\nmean ($0.79$) discloses',
                              'median; the median ($0.96$) is the more representative capability ceiling, the\nmean ($0.71$) discloses')
                              
    # Fix UDR bounds in prose
    content = content.replace('barely exceeds the lower bound ($0.42$--$0.57$)',
                              'barely exceeds the lower bound ($0.35$--$0.61$)')
    content = content.replace('degrades again ($0.63$--$0.89$)',
                              'degrades again ($0.63$--$0.89$)')
    
    # Fix ADR bounds in prose
    content = content.replace('best fixed UDR\n($0.86$ vs.\\ $0.98$)',
                              'best fixed UDR\n($0.86$ vs.\\ $0.98$)')
                              
    # Fix Table 2 entirely
    table_old = r"""Source\\rightarrowtarget \(lower bound\) & \$0\.43\$ \(\$0\.38\$\) & \-2\.49\\pm0\.26 & \$0\.43\$ \(\$0\.34\$\) & \-2\.79\\pm0\.62 \\\\
Target\\rightarrowtarget \(upper bound\) & \$0\.79\$ \(\$0\.89\$\) & \-1\.48\\pm1\.55 & \$0\.79\$ \(\$0\.76\$\) & \-1\.48\\pm0\.50 \\\\
\\midrule
UDR \[\0\.5,2\.0\] \(neg\.\\ control\)        & \$0\.42\$ \(\$0\.34\$\) & \-2\.89\\pm0\.63 & \$0\.57\$ \(\$0\.44\$\) & \-2\.19\\pm0\.95 \\\\
UDR \[\0\.5,5\.5\] \(brackets target\)      & \$\\mathbf\{0\.98\}\$ \(\$1\.00\$\) & \-0\.62\\pm0\.10 & \$0\.93\$ \(\$0\.96\$\) & \-0\.88\\pm0\.26 \\\\
UDR \[\0\.1,15\.0\] \(over-wide\)           & \$0\.63\$ \(\$0\.88\$\) & \-1\.62\\pm1\.52 & \$\\mathbf\{0\.89\}\$ \(\$0\.88\$\) & \-1\.00\\pm0\.28 \\\\
ADR \[\0\.1,15\.0\]                       & \$0\.86\$ \(\$0\.89\$\) & \-0\.98\\pm0\.31 & \$0\.76\$ \(\$0\.62\$\) & \-1\.98\\pm0\.32 \\\\"""

    table_new = r"""Source\rightarrowtarget (lower bound) & $0.78$ ($0.82$) & $-1.50\pm0.60$ & $0.43$ ($0.44$) & $-2.60\pm0.58$ \\
Target\rightarrowtarget (upper bound) & $0.71$ ($0.96$) & $-1.53\pm1.79$ & $\mathbf{0.79}$ ($0.74$) & $-3.63\pm0.11$ \\
\midrule
UDR $[0.5,2.0]$ (neg.\ control)        & $0.35$ ($0.30$) & $-2.53\pm0.74$ & $0.61$ ($0.58$) & $-2.08\pm0.93$ \\
UDR $[0.5,5.5]$ (brackets target)      & $\mathbf{0.98}$ ($0.98$) & $-0.51\pm0.11$ & $0.85$ ($0.86$) & $-0.96\pm0.30$ \\
UDR $[0.1,15.0]$ (over-wide)           & $0.63$ ($0.82$) & $-1.93\pm2.12$ & $0.89$ ($0.90$) & $-1.08\pm0.40$ \\
ADR $[0.1,15.0]$                       & $0.86$ ($0.92$) & $-1.01\pm0.23$ & $0.76$ ($0.78$) & $-1.80\pm0.40$ \\"""
    
    content = re.sub(table_old, table_new, content)
    
    with open(filename, 'w') as f:
        f.write(content)

fix_file("report_drafts/FAIML_RL_26_report/sec/4_results.tex")
print("Fixed 4_results.tex")
