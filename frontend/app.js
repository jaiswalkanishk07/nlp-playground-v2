// Frontend only: collect inputs, call Python, render returned observations.
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => {const node=document.createElement(tag); if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node;};
const experiments={
 mining:{name:'Text Mining',ref:'01',objective:'Discover repeated terms and extract patterns from unstructured text.',formula:'relative frequency = count / N',task:'Try changing the regex target, or paste a small HTML fragment and enable HTML extraction.',fields:[['text','Source text','area','Text mining finds patterns in text. Text data can reveal useful patterns. Contact lab@example.org. #NLP 2026'],['html','Extract text from HTML','check',false],['pattern','Regex target','select','words',[['words','Words'],['numbers','Numbers'],['emails','Email addresses'],['hashtags','Hashtags']]]]},
 preprocessing:{name:'Text Preprocessing',ref:'02',objective:'Compare how cleaning and morphological operations change a sequence of tokens.',formula:'raw text → tokens → normalized tokens',task:'Compare stemming with lemmatization on “running”, “studies” and “better”. NLTK data is required for stop words, POS and lemmas.',fields:[['text','Raw text','area','The students were running and studying. They studied better methods, and the dogs were playing!'],['lower','Lowercase','check',true],['punct','Remove punctuation-only tokens','check',true],['stop','Remove English stop words','check',true],['morph','Morphology','select','stem',[['none','None'],['stem','Porter stemming'],['lemma','WordNet lemmatization']]],['pos','Show POS tags','check',false]]},
 representation:{name:'Text Representation',ref:'03',objective:'Transform documents into numerical vectors and compare their similarity.',formula:'TF-IDF = (count / length) × log₁₀(N / DF)',task:'Add a word to every document. Observe how its IDF becomes zero. Switch between count and weighted matrices.',fields:[['text','Corpus · one document per line','area','I like machine learning\nI like deep learning\nText mining uses machine learning'],['mode','Representation','select','tfidf',[['bow','Bag of words / DTM'],['tfidf','TF-IDF'],['integer','Integer encoding & padding'],['onehot','One-hot vectors']]],['length','Padding length','range',8,[1,40,1]]]},
 language:{name:'Language Model',ref:'04',objective:'Estimate next-word probabilities from observed n-gram frequencies.',formula:'P(w | h) = count(h,w) / count(h)',task:'Switch between bigrams and trigrams. Try an unseen context and notice that the unsmoothed model cannot predict it.',fields:[['text','Training corpus · one sequence per line','area','I like machine learning\nI like text mining\nI like machine learning\nWe like natural language processing\nI like natural language processing'],['n','Window size n','select','2',[['1','Unigram'],['2','Bigram'],['3','Trigram']]],['prompt','Context / prompt','text','I like']]},
 classification:{name:'Classification',ref:'05',objective:'Train a small multinomial Naïve Bayes classifier and inspect the evidence for each prediction.',formula:'log P(c) + Σ log P(w | c)',task:'Change the smoothing alpha, modify the training documents, then test an unfamiliar sentence. The test set is separate from training.',fields:[['text','Training data · label | document','area','positive | I love this movie\npositive | excellent and enjoyable film\npositive | great story and good acting\npositive | good movie and excellent story\nnegative | I hate this movie\nnegative | terrible and boring film\nnegative | bad story and poor acting\nnegative | bad movie and terrible story'],['query','Text to classify','text','good story and excellent acting'],['alpha','Additive smoothing α','range',1,[0.01,5,0.01]],['test','Held-out labeled test data (optional)','area','positive | great movie\nnegative | boring story\npositive | enjoyable acting\nnegative | poor film']]}
};
let current='mining', timer, controller, revision=0;
const saved={};
for(const [key,e] of Object.entries(experiments)){const b=el('button',e.name);b.dataset.key=key;b.addEventListener('click',()=>location.hash=key);$('tabs').append(b);}
function invalidate(){clearTimeout(timer);revision++;if(controller)controller.abort();}

async function scrapeWebsite() {

    try {
        const response = await fetch(
            (window.API_BASE || "") + "/api/scrape"
        );

        if (!response.ok) {
            throw new Error("Scraping failed");
        }

        const data = await response.json();

        if (current !== "mining") return;

        // Insert scraped text into the existing input
        const input = document.querySelector(
            '[data-field="text"]'
        );

        input.value = data.text;

        // The extracted content is already plain text
        document.querySelector(
            '[data-field="html"]'
        ).checked = false;

        saved[current] = readInputs();

        // Run the existing text mining algorithm
        run();

    } catch (error) {
        alert(error.message);
    }
}

function selectExperiment(){invalidate();const key=location.hash.slice(1);current=Object.hasOwn(experiments,key)?key:'mining';const e=experiments[current];for(const b of $('tabs').children)b.setAttribute('aria-current',String(b.dataset.key===current));$('title').textContent=e.name;$('ref').textContent=e.ref;$('objective').textContent=e.objective;$('formula').textContent=e.formula;$('task').textContent=e.task;$('controls').replaceChildren();
 for(const [name,label,type,initial,options] of e.fields){const wrap=el('label',undefined,'field');let node;const v=saved[current]?.[name]??initial;
 if(type==='area'){node=el('textarea');node.rows=name==='text'?7:4;node.maxLength=8000;node.value=v;wrap.append(label,node);}
 else if(type==='select'){node=el('select');for(const [value,caption] of options){const option=el('option',caption);option.value=value;node.append(option);}node.value=v;wrap.append(label,node);}
 else {node=el('input');node.type=type==='check'?'checkbox':type;if(type==='check'){node.checked=v;wrap.append(node,' '+label);}else if(type==='range'){[node.min,node.max,node.step]=options;node.value=v;const output=el('span',' '+v);node.addEventListener('input',()=>output.textContent=' '+node.value);wrap.append(label,output,node);}else{node.value=v;node.maxLength=8000;wrap.append(label,node);}}
 node.dataset.field=name;node.addEventListener('input',()=>{saved[current]=readInputs();invalidate();if($('live').checked){$('status').textContent='Input changed…';timer=setTimeout(run,350);}else $('status').textContent='Changed · click Run';});$('controls').append(wrap);
    }

    if (current === "mining") {
        const button = document.createElement("button");

        button.textContent = "Scrape sample website";
        button.onclick = scrapeWebsite;

        $("controls").prepend(button);
    }

    clearResults();
    run();
}function readInputs(){const result={};for(const node of $('controls').querySelectorAll('[data-field]'))result[node.dataset.field]=node.type==='checkbox'?node.checked:node.type==='range'?Number(node.value):node.value;return result;}
function clearResults(){for(const id of ['stages','metrics','chart','tables','observation'])$(id).replaceChildren();$('code').textContent='Run an experiment to inspect the Python function.';}
async function run(){invalidate();const id=revision;controller=new AbortController();$('status').textContent='Computing in Python…';const start=performance.now();
 try{const base=(window.API_BASE||'').replace(/\/$/,'');const response=await fetch(base+'/api/'+current,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(readInputs()),signal:controller.signal});const data=await response.json();if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Request failed');if(id!==revision)return;render(data);$('status').textContent='Python complete · '+Math.round(performance.now()-start)+' ms round trip';}
 catch(error){if(id!==revision||error.name==='AbortError')return;clearResults();$('status').textContent='Experiment failed';$('observation').textContent=error.message+' — check the Python server and config.js if connection failed.';}}
function render(data){clearResults();for(const s of data.stages){const block=el('div',undefined,'stage');block.append(el('h4',s.title));if(s.tokens){const row=el('div',undefined,'tokens');for(const token of s.tokens.slice(0,160))row.append(el('span',token,'token'));if(s.tokens.length>160)row.append(el('span',`+ ${s.tokens.length-160} more`));if(!s.tokens.length)row.append(el('span','No tokens','hint'));block.append(row);}if(s.text!==undefined)block.append(el('p',s.text));$('stages').append(block);}
 for(const [k,v] of Object.entries(data.metrics)){const row=el('div',undefined,'metric');row.append(el('span',k),el('strong',v));$('metrics').append(row);}
 const chart=data.chart;$('chart').append(el('h4',chart.title));const max=chart.probability?1:Math.max(1,...chart.items.map(x=>x[1]));for(const [label,value] of chart.items){const row=el('div',undefined,'barrow'),track=el('div',undefined,'track'),bar=el('div',undefined,'bar');bar.style.width=(100*value/max)+'%';track.append(bar);row.append(el('span',label),track,el('span',chart.probability?(value*100).toFixed(1)+'%':String(value)));$('chart').append(row);}if(!chart.items.length)$('chart').append(el('p','No observed values','hint'));
 for(const t of data.tables){$('tables').append(el('h4',t.title));const wrap=el('div',undefined,'tablewrap'),table=el('table'),head=el('thead'),tr=el('tr'),body=el('tbody');for(const h of t.headers)tr.append(el('th',h));head.append(tr);table.append(head);let max=1;if(t.heatmap)max=Math.max(1e-12,...t.rows.flatMap(row=>row.slice(1).filter(v=>typeof v==='number')));for(const row of t.rows){const line=el('tr');row.forEach((v,i)=>{const cell=el('td',v??'—');if(t.heatmap&&i>0&&typeof v==='number')cell.style.backgroundColor=`rgba(20,107,145,${0.04+0.42*v/max})`;line.append(cell);});body.append(line);}table.append(body);wrap.append(table);$('tables').append(wrap);}
 $('observation').textContent=data.note;$('code').textContent=data.code;
}
$('run').addEventListener('click',run);$('reset').addEventListener('click',()=>{delete saved[current];selectExperiment();});$('live').addEventListener('change',()=>{invalidate();if($('live').checked)run();});window.addEventListener('hashchange',selectExperiment);selectExperiment();
