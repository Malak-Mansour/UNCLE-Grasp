const progress=document.getElementById('progress');
window.addEventListener('scroll',()=>{const h=document.documentElement;progress.style.width=`${(h.scrollTop/(h.scrollHeight-h.clientHeight))*100}%`});
document.getElementById('copyBib').addEventListener('click',async e=>{const text=e.currentTarget.nextElementSibling.innerText;await navigator.clipboard.writeText(text);e.currentTarget.textContent='Copied';setTimeout(()=>e.currentTarget.textContent='Copy',1400)});
