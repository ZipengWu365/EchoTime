"""Execute the reviewed local Python examples with the selected EchoTime environment."""
import html
from pathlib import Path
import re
import os
from tempfile import TemporaryDirectory
import subprocess
import echotime as et
import numpy as np

root=Path(__file__).resolve().parents[1]
samples=0
print('EchoTime',et.__version__,'backend',et.similarity_backend_info()['effective'])
with TemporaryDirectory() as directory:
    os.chdir(directory)
    for page in sorted((root/'content').glob('*.html')):
        for i,block in enumerate(re.findall(r'<code class="language-python">(.*?)</code>',page.read_text(),re.S)):
            if 'echotime-signals.csv' in block:
                # Write the same raw pair as the displayed default.
                js="const {signals,initial}=require(process.argv[1]);"
                js+="""
                const [a,b]=signals(initial,false);
                console.log('sample,A,B');
                a.forEach((v,i)=>console.log([i,v,b[i]].join(',')));

                """
                raw=subprocess.check_output(['node','-e',js,str(root/'assets'/'lab.js')],text=True)
                Path('echotime-signals.csv').write_text(raw)
                assert len(raw.splitlines())==194
            name=f'{page.name} #{i+1}'
            print(name)
            exec(compile(html.unescape(block),name,'exec'),{})
            samples+=1
print('PASS',samples)
