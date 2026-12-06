import hashlib
import random
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from features import extract_features, cosine_similarity, euclidean_distance

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / 'textures'
INDEX = ROOT / 'texture_features_v2.npz'
st.set_page_config(page_title='TextureBloom — A study in surfaces', layout='wide', initial_sidebar_state='collapsed')
st.markdown('''<style>
.stApp {background:#faf8f4;color:#302a28;}
.block-container {max-width:1150px;padding-top:5rem;padding-bottom:3rem;}
[data-testid="stHeader"] {background:transparent;}
h1,h2,h3 {font-family:Georgia,serif !important;font-weight:400 !important;letter-spacing:-.035em;}
.stApp p,.stApp label,.stApp button {font-family:Arial,sans-serif;}
.brand {font: bold 30px Georgia,serif;letter-spacing:-1px;color:#302a28;}
.credit {display:block;font:italic 600 12px Georgia,serif;letter-spacing:.015em;color:#96656f;margin-top:5px;text-transform:none;}
.nav {display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #d8d1c8;padding:0 0 18px;}
.eyebrow {font:600 13px Arial,sans-serif;letter-spacing:.15em;color:#655650;text-transform:uppercase;}
.hero .eyebrow {font-size:14px;letter-spacing:.16em;}
[data-testid="stCaptionContainer"] p {font-size:14px !important;line-height:1.55;color:#625955 !important;}
@media (max-width:600px) {.nav {gap:16px;flex-wrap:wrap;} .nav .eyebrow {font-size:12px;}}
.hero {padding:35px 0 24px;}
.hero h1 {font-size:clamp(42px,6vw,82px);line-height:1.02;margin:12px 0;color:#302a28;}
.hero em {color:#96656f;font-weight:400;}
.hero p {max-width:640px;color:#625955;font-size:17px;line-height:1.65;}
.swatch {height:8px;margin:12px 0 6px;}
[data-testid="stImage"] img {border-radius:0 !important;}
.stButton button {border-radius:2px;border:1px solid #a08d87;font-size:13px;}
[data-testid="stFileUploaderDropzone"] {background:#eee2e3;border-radius:2px;}
.rule {border-top:1px solid #d8d1c8;margin:32px 0 16px;}
</style>''', unsafe_allow_html=True)

@st.cache_data(show_spinner='Indexing the texture archive…')
def load_index(manifest):
    # Reuse the saved feature matrix only when the dataset has not changed.
    signature = hashlib.sha256(repr(manifest).encode()).hexdigest()
    try:
        with np.load(INDEX, allow_pickle=False) as data:
            if str(data['signature'].item()) == signature:
                return data['paths'].tolist(), data['features'], data['hashes'].tolist()
    except (OSError, ValueError, KeyError):
        pass
    paths, vectors, hashes = [], [], []
    for name, _, _ in manifest:
        path = ROOT / name
        try:
            with Image.open(path) as im:
                vectors.append(extract_features(im))
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            paths.append(name)
        except (OSError, ValueError):
            continue
    matrix = np.asarray(vectors)
    if paths:
        np.savez_compressed(INDEX, signature=signature, paths=paths, features=matrix, hashes=hashes)
    return paths, matrix, hashes

@st.cache_data(show_spinner=False)
def thumbnail(name):
    with Image.open(ROOT / name) as im:
        return ImageOps.fit(im.convert('RGB'), (420, 420))

def category(name):
    p = Path(name)
    return (p.parent.name if p.parent.name not in ('textures', 'images') else p.stem.split('_')[0]).replace('_',' ').title()

def label(name):
    return f'{category(name)} / {Path(name).stem}'

st.markdown('<div class="nav"><div><span class="brand">texturebloom.</span><span class="credit">Designed &amp; developed by Asma Manzoor</span></div><span class="eyebrow">A study in surfaces &nbsp; / &nbsp; 001</span></div><div class="hero"><span class="eyebrow">The digital texture archive</span><h1>Look closer.<br><em>Feel the difference.</em></h1><p>An exploration of surfaces, patterns and the details we overlook. Discover visual connections across a collection of textures.</p></div>', unsafe_allow_html=True)
manifest = tuple((str(p.relative_to(ROOT)), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(FOLDER.rglob('*')) if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
paths, matrix, hashes = load_index(manifest)
if not paths:
    st.warning('Add images to the textures folder, then reload the page.')
    st.stop()
categories = sorted(set(map(category, paths)))
colors = ['#d9b7bc','#b8bf9e','#ccc4db']
preferred = ['Pleated','Woven','Marbled']
hero_categories = [c for c in preferred if c in categories]
hero_categories += [c for c in categories if c not in hero_categories]
for i, (col, cat) in enumerate(zip(st.columns(3), hero_categories[:3])):
    name = next(p for p in paths if category(p)==cat)
    with col:
        st.image(thumbnail(name), width="stretch")
        st.markdown(f'<div class="swatch" style="background:{colors[i]}"></div>',unsafe_allow_html=True)
        st.caption(f'0{i+1} / {cat.upper()}')
st.caption(f'{len(paths):,} indexed images   /   {len(categories)} texture categories')
st.markdown('<div class="rule"></div>',unsafe_allow_html=True)
st.header('Find your texture.')
mode = st.radio('Search mode', ['Upload an image','Explore the collection','Surprise me'], horizontal=True, label_visibility='collapsed')
query = None
query_hash = None
query_name = ''
if mode == 'Upload an image':
    uploaded = st.file_uploader('Choose a JPG or PNG photograph', type=['jpg','jpeg','png'])
    if uploaded:
        try:
            with Image.open(uploaded) as im:
                query = im.convert('RGB')
            query_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
            query_name = uploaded.name
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error('This image could not be opened. Try another JPG or PNG.')
    st.caption('For best matches, use a close-up of a surface or fabric.')
elif mode == 'Explore the collection':
    cat = st.selectbox('Browse by texture', categories)
    options = [p for p in paths if category(p)==cat]
    page_count = max(1,(len(options)+7)//8)
    page = st.selectbox('Collection page', list(range(1,page_count+1)), key=f'page_{cat}')
    visible = options[(page-1)*8:page*8]
    if st.session_state.get('archive_choice') not in options:
        st.session_state.archive_choice = options[0]
    for i, name in enumerate(visible):
        if i%4==0: cols=st.columns(4)
        with cols[i%4]:
            st.image(thumbnail(name), width="stretch")
            if st.button(Path(name).stem, key='pick_'+name, width="stretch"):
                st.session_state.archive_choice = name
    choice = st.session_state.archive_choice
    with Image.open(ROOT/choice) as im: query=im.convert('RGB')
    query_hash = hashes[paths.index(choice)]
    query_name = label(choice)
else:
    if st.session_state.get('surprise_choice') not in paths or st.button('Surprise me again ↗'):
        st.session_state.surprise_choice = random.choice(paths)
    choice = st.session_state.surprise_choice
    with Image.open(ROOT/choice) as im: query=im.convert('RGB')
    query_hash = hashes[paths.index(choice)]
    query_name = label(choice)

left,right = st.columns(2)
with left: method=st.selectbox('Compare using', ['Cosine similarity','Euclidean distance','Compare both'])
with right: top_k=st.slider('Number of matches', 1, 10, 5)
if query is not None:
    st.markdown('<div class="rule"></div>',unsafe_allow_html=True)
    qcol, info=st.columns([1,3])
    with qcol: st.image(ImageOps.fit(query,(420,420)),width="stretch")
    with info:
        st.caption('YOUR QUERY')
        st.subheader(query_name)
        st.write('Matching surface patterns using Local Binary Patterns (LBP). Exact file matches are excluded.')
    vector=extract_features(query)
    # Exclude identical file bytes, not just equal feature vectors.
    valid=np.array([h!=query_hash for h in hashes],dtype=bool)
    ids=np.flatnonzero(valid)
    if not len(ids): st.info('No other images are available.')
    else:
        def results(which, columns_count):
            if which=='Cosine similarity':
                scores=np.array([cosine_similarity(vector,v) for v in matrix])
                order=ids[np.argsort(-scores[ids],kind='stable')][:top_k]
            else:
                scores=np.array([euclidean_distance(vector,v) for v in matrix])
                order=ids[np.argsort(scores[ids],kind='stable')][:top_k]
            st.subheader(which)
            st.caption('Higher is closer' if which=='Cosine similarity' else 'Lower is closer')
            for rank, idx in enumerate(order):
                if rank%columns_count==0: cols=st.columns(columns_count)
                with cols[rank%columns_count]:
                    st.image(thumbnail(paths[idx]),width="stretch")
                    st.caption(f'{rank+1:02d} / {category(paths[idx]).upper()}')
                    st.write(f'{scores[idx]*100:.2f}% similarity' if which=='Cosine similarity' else f'{scores[idx]:.4f} distance')
        st.header('Related surfaces.')
        if method=='Compare both':
            a,b=st.columns(2)
            with a: results('Cosine similarity',2)
            with b: results('Euclidean distance',2)
        else: results(method,3)
st.markdown('<div class="rule"></div>',unsafe_allow_html=True)
with st.expander('About the archive'):
    st.write('TextureBloom extracts normalized grayscale LBP histograms, stores them in a NumPy archive, and ranks the collection using cosine similarity or Euclidean distance. It compares patterns, not object identity. Similarity scores are not probabilities.')
    st.markdown('Dataset: [Describable Textures Dataset (DTD)](https://www.robots.ox.ac.uk/~vgg/data/dtd/), Cimpoi et al., CVPR 2014. Images are provided for research; check applicable image rights before public redistribution.')
st.markdown('''<div class="nav" style="border-bottom:0;padding:12px 0 0;flex-wrap:wrap;gap:12px"><span class="brand">texturebloom.</span><span class="eyebrow">A study in surfaces</span></div><div class="eyebrow" style="margin-top:12px">A multimedia retrieval project</div>''', unsafe_allow_html=True)
