import json
from ice.reason import brain_complete

history = '  step?: open_url({"url": "https://youtube.com"}) -> ✓\n'
context = f'''USER INSTRUCTION: open youtube
SCREEN INFO: Resolution: 1920x1080
Detected UI Elements:
  [0] YouTube — center(500,500) bbox(0,0,1000,1000)

RECENT ACTIONS:
{history}
'''

resp = brain_complete(context)
print('Response:')
print(resp)
