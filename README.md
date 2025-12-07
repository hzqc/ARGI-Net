# ARGI-Net
About the open-source code of ARGI-Net

This project consists of three core scripts.
-------------------------------------------------------------------------------------------------------------------------------------------------------------------
1)new.py — Model definitions.

2)newmain1.py — Complete workflow for training, validation, visualization, and metric evaluation.

3)tsk1.py — Visualizes TSK fuzzy layer membership functions and rule activation strengths independently, facilitating interpretability analysis.

---------------------------------------------------------------------------------------------------------------------------------------------------------------------
When using tsk1.py,

enter python tsk1.py yourmodel.pth

Will generate in ./explain3_fig/: avg_rule_act_all.png  —— Average activation intensity of each rule (log-scale)
