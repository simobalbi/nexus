"""Attiva l'avviso serale di NEXUS Flow sul Mac (dal lunedì al venerdì alle 22:45, dopo la chiusura americana).
Se a quell'ora il Mac dorme, il controllo parte appena lo riapri. Per disattivarlo: python3 installa_avviso.py --togli"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LABEL = "com.nexusflow.avviso"
PLIST = os.path.expanduser(f"~/Library/LaunchAgents/{LABEL}.plist")
LOG = os.path.join(ROOT, "data", "nexus_flow_avviso.log")

if "--togli" in sys.argv:
    subprocess.run(["launchctl", "unload", PLIST], check=False)
    if os.path.exists(PLIST):
        os.remove(PLIST)
    print("Avviso disattivato."); sys.exit()

os.makedirs(os.path.dirname(LOG), exist_ok=True)
os.makedirs(os.path.dirname(PLIST), exist_ok=True)
days = "".join(f"<dict><key>Weekday</key><integer>{d}</integer><key>Hour</key><integer>22</integer><key>Minute</key><integer>45</integer></dict>" for d in range(1, 6))
open(PLIST, "w").write(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>{LABEL}</string>
<key>ProgramArguments</key><array><string>{sys.executable}</string><string>{os.path.join(ROOT, 'nexus_flow_avviso.py')}</string></array>
<key>WorkingDirectory</key><string>{ROOT}</string>
<key>StartCalendarInterval</key><array>{days}</array>
<key>StandardOutPath</key><string>{LOG}</string><key>StandardErrorPath</key><string>{LOG}</string>
</dict></plist>""")
subprocess.run(["launchctl", "unload", PLIST], check=False, capture_output=True)
subprocess.run(["launchctl", "load", PLIST], check=True)
subprocess.run([sys.executable, os.path.join(ROOT, "nexus_flow_avviso.py"), "--prova"], check=False)
print(f"Avviso attivo: dal lunedì al venerdì alle 22:45. Registro: {LOG}")
