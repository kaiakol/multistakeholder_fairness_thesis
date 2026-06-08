import os
import time
import json
import requests
import pandas as pd
from collections import defaultdict

GENRES_ML_100K = [
    'unknown', 'Action', 'Adventure', 'Animation',
    'Children', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
    'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
    'Thriller', 'War', 'Western'
]

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.realpath(os.path.join(THIS_DIR, '..'))
RAW_DIR = os.path.join(ROOT, 'movielens', 'raw', 'ml-100k')
STAT_DIR = os.path.join(ROOT, 'movielens', 'statistics', 'ml-100k')
OUT_DIR = os.path.join(ROOT, 'output', 'recbole', 'ml100k_imdb')
CACHE_PATH = os.path.join(ROOT, 'output', 'recbole', 'ml100k_imdb_tmdb_cache.json')

os.makedirs(OUT_DIR, exist_ok=True)

# Output filenames
INTER_FILE = os.path.join(OUT_DIR, 'ml100k_imdb.inter')
ITEM_FILE = os.path.join(OUT_DIR, 'ml100k_imdb.item')
USER_FILE = os.path.join(OUT_DIR, 'ml100k_imdb.user')


def _load_interactions():
    # u.data: user id, item id, rating, timestamp (tab separated, no header)
    inter = pd.read_csv(
        os.path.join(RAW_DIR, 'u.data'),
        sep='\t', header=None, names=['user_id', 'item_id', 'rating', 'timestamp'], dtype={
            'user_id': int, 'item_id': int, 'rating': float, 'timestamp': int
        }
    )
    return inter


def _load_item_base():
    # u.item: id|title|release_date|video_release_date|url|19 genre flags
    item = pd.read_csv(
        os.path.join(RAW_DIR, 'u.item'),
        sep='|', header=None, encoding='latin-1', names=['item_id', 'title', 'release_date', 'video_release_date', 'url'] + GENRES_ML_100K,
        dtype=str
    )
    # Convert genre flags to list
    genre_cols = GENRES_ML_100K
    def _genres(row):
        g = []
        for c in genre_cols:
            try:
                if int(row[c]) == 1:
                    g.append(c.lower())
            except Exception:
                pass
        return '|'.join(g)
    item['genres'] = item.apply(_genres, axis=1)
    # Keep necessary columns
    item = item[['item_id', 'title', 'genres']]
    # item_id to int
    item['item_id'] = item['item_id'].astype(int)
    return item


def _load_preprocessed_titles():
    # preprocessed_titles: id|old_title|year|new_title|alias (pipe)
    pt = pd.read_csv(
        os.path.join(STAT_DIR, 'preprocessed_titles'), sep='|', header=0, dtype=str
    )
    pt['id'] = pt['id'].astype(int)
    pt = pt.rename(columns={'id': 'item_id'})
    # Only keep: item_id, year, new_title
    pt = pt[['item_id', 'year', 'new_title']]
    return pt


def _load_person_maps():
    # director.map & writer.map: movie_id\tdirector_id or writer_id (can have multiple rows per movie)
    def _load_map(fname, id_col):
        if not os.path.isfile(fname):
            return defaultdict(list)
        df = pd.read_csv(fname, sep='\t', header=0, dtype=str)
        df['movie_id'] = df['movie_id'].astype(int)
        m = defaultdict(list)
        for _, r in df.iterrows():
            m[int(r['movie_id'])].append(r[id_col])
        return m
    dir_map = _load_map(os.path.join(RAW_DIR, 'director.map'), 'director_id')
    wri_map = _load_map(os.path.join(RAW_DIR, 'writer.map'), 'writer_id')
    return dir_map, wri_map


def _load_ml2imdb_all():
    #Return mapping: ml_id -> list of candidate IMDb IDs (ordered).
    mt_path = os.path.join(STAT_DIR, 'matched_title.pd')
    if not os.path.isfile(mt_path):
        return {}
    df = pd.read_csv(mt_path, sep='\t', header=0, dtype=str)
    mapping = {}
    for _, r in df.iterrows():
        try:
            ml_id = int(r['ml_id'])
        except Exception:
            continue
        imdb_ids = str(r['imdb_id']).split('/') if pd.notna(r['imdb_id']) else []
        imdb_ids = [s.strip() for s in imdb_ids if s and s.strip()]
        if imdb_ids:
            mapping[ml_id] = imdb_ids
    return mapping


def _load_tmdb_cache():
    if os.path.isfile(CACHE_PATH):
        try:
            with open(CACHE_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_tmdb_cache(cache):
    try:
        with open(CACHE_PATH, 'w', encoding='utf-8') as f:
            json.dump(cache, f)
    except Exception:
        pass


def _tmdb_request(url, params=None, headers=None, sleep=0.26):
    #Basic TMDB GET with small delay to respect rate limits (~4 req/s).
    #Supports TMDB v3 (api_key param) and v4 (Authorization: Bearer ...) auth.
    time.sleep(sleep)
    resp = requests.get(url, params=(params or {}), headers=(headers or {}), timeout=15)
    resp.raise_for_status()
    return resp.json()


def _get_tmdb_auth():
    #Return a tuple (auth_params, auth_headers) based on env vars.
    #Priority: v4 token (TMDB_V4_TOKEN or TMDB_BEARER) > v3 api_key (TMDB_API_KEY).
    bearer = os.environ.get('TMDB_V4_TOKEN') or os.environ.get('TMDB_BEARER')
    api_key = os.environ.get('TMDB_API_KEY')
    auth_params, auth_headers = {}, {}
    if bearer:
        auth_headers = {"Authorization": f"Bearer {bearer}"}
    elif api_key:
        auth_params = {"api_key": api_key}
    return auth_params, auth_headers


def _fetch_details_for_tmdb_id(tmdb_id, auth_params, auth_headers):
    #Fetch producers, system_id_list (US-only), production_id_list, and actor_id_list by TMDB movie id.
    base = 'https://api.themoviedb.org/3'
    producers = []
    actor_ids = []
    try:
        credits = _tmdb_request(
            f'{base}/movie/{tmdb_id}/credits',
            params=(auth_params or {}),
            headers=auth_headers,
        )
        for c in (credits.get('crew') or []):
            job = str(c.get('job') or '').lower()
            if 'producer' in job:
                pid = c.get('id')
                if pid is not None:
                    producers.append({'id': pid, 'name': c.get('name'), 'job': c.get('job')})
        cast = credits.get('cast') or []
        selected = []
        for m in cast:
            if len(selected) >= 5:
                break
            if str(m.get('known_for_department') or '').strip().lower() == 'acting' and m.get('id') is not None:
                selected.append(str(int(m.get('id'))))
        actor_ids = selected
    except Exception:
        pass

    provider_ids = []
    if not os.environ.get('TMDB_SKIP_PROVIDERS'):
        try:
            prov_json = _tmdb_request(
                f'{base}/movie/{tmdb_id}/watch/providers',
                params=(auth_params or {}),
                headers=auth_headers,
            )
            results = prov_json.get('results') or {}
            # US-only, no fallback
            if 'US' in results:
                entry = results.get('US') or {}
                ids_seen = set()
                for cat in ('flatrate', 'rent', 'buy', 'ads', 'free'):
                    lst = entry.get(cat) or []
                    for p in lst:
                        pid = p.get('provider_id')
                        if pid is not None:
                            try:
                                v = int(pid)
                                if v not in ids_seen:
                                    ids_seen.add(v)
                                    provider_ids.append(str(v))
                            except Exception:
                                pass
        except Exception:
            pass

    company_ids = []
    if not os.environ.get('TMDB_SKIP_COMPANIES'):
        try:
            details = _tmdb_request(
                f'{base}/movie/{tmdb_id}',
                params=(auth_params or {}),
                headers=auth_headers,
            )
            comps = details.get('production_companies') or []
            ids_seen = set()
            for c in comps:
                cid = c.get('id')
                if cid is not None:
                    try:
                        v = int(cid)
                        if v not in ids_seen:
                            ids_seen.add(v)
                            company_ids.append(str(v))
                    except Exception:
                        pass
        except Exception:
            pass

    return {
        'tmdb_id': tmdb_id,
        'producers': producers,
        'system_id_list': '|'.join(provider_ids),
        'production_id_list': '|'.join(company_ids),
        'actor_id_list': '|'.join(actor_ids),
    }


def _fetch_for_imdb(imdb_id, auth_params, auth_headers, cache):
    #Return enriched dict for an IMDb ID; populates/updates cache.
    #Supports force-refresh via env vars: TMDB_REFRESH_PROVIDERS, TMDB_REFRESH_ACTORS,
    #TMDB_REFRESH_COMPANIES, TMDB_REFRESH_ALL.

    force_refresh_all = os.environ.get('TMDB_REFRESH_ALL') == '1'
    force_refresh_providers = os.environ.get('TMDB_REFRESH_PROVIDERS') == '1'
    force_refresh_actors = os.environ.get('TMDB_REFRESH_ACTORS') == '1'
    force_refresh_companies = os.environ.get('TMDB_REFRESH_COMPANIES') == '1'

    if imdb_id in cache:
        cached = cache[imdb_id]
        if isinstance(cached, dict) and cached.get('tmdb_id') is not None:
            tmdb_id = cached.get('tmdb_id')
            need_producers = force_refresh_all or (not cached.get('producers'))
            need_providers = force_refresh_providers or force_refresh_all or (not cached.get('system_id_list'))
            need_companies = force_refresh_companies or force_refresh_all or (not cached.get('production_id_list'))
            need_actors = force_refresh_actors or force_refresh_all or (not cached.get('actor_id_list'))
            if need_producers or need_providers or need_companies or need_actors:
                details = _fetch_details_for_tmdb_id(tmdb_id, auth_params, auth_headers)
                if need_producers and details.get('producers') is not None:
                    cached['producers'] = details['producers']
                if need_providers and details.get('system_id_list') is not None:
                    cached['system_id_list'] = details['system_id_list']
                if need_companies and details.get('production_id_list') is not None:
                    cached['production_id_list'] = details['production_id_list']
                if need_actors and details.get('actor_id_list') is not None:
                    cached['actor_id_list'] = details['actor_id_list']
                cache[imdb_id] = cached
        return cached

    base = 'https://api.themoviedb.org/3'
    try:
        data = _tmdb_request(
            f'{base}/find/{imdb_id}',
            params={"external_source": "imdb_id", **(auth_params or {})},
            headers=auth_headers,
        )
    except Exception:
        cache[imdb_id] = {}
        return cache[imdb_id]

    movie_results = data.get('movie_results') or []
    if not movie_results:
        cache[imdb_id] = {}
        return cache[imdb_id]
    tmdb_id = movie_results[0].get('id')
    if not tmdb_id:
        cache[imdb_id] = {}
        return cache[imdb_id]

    details = _fetch_details_for_tmdb_id(tmdb_id, auth_params, auth_headers)
    result = {
        'tmdb_id': tmdb_id,
        'producers': details.get('producers', []),
        'system_id_list': details.get('system_id_list', ''),
        'production_id_list': details.get('production_id_list', ''),
        'actor_id_list': details.get('actor_id_list', ''),
    }
    cache[imdb_id] = result
    return result


def _find_tmdb_by_title_year(title, year, auth_params, auth_headers):
    #Search TMDB by title and optional year, return tmdb_id or None
    base = 'https://api.themoviedb.org/3'
    if not title:
        return None
    params = {'query': title, **(auth_params or {})}
    try:
        y = int(float(year)) if year and str(year).strip() else None
    except Exception:
        y = None
    if y:
        params['year'] = y
        params['primary_release_year'] = y
    try:
        data = _tmdb_request(f'{base}/search/movie', params=params, headers=auth_headers)
        results = data.get('results') or []
        if not results:
            return None
        tnorm = str(title).strip().lower()
        for r in results:
            names = [str(r.get('title') or '').strip().lower(), str(r.get('original_title') or '').strip().lower()]
            if tnorm and (tnorm in names):
                return r.get('id')
        return results[0].get('id')
    except Exception:
        return None


def _build_item_file():
    base = _load_item_base()
    pt = _load_preprocessed_titles()
    dir_map, wri_map = _load_person_maps()
    ml2imdb_all = _load_ml2imdb_all()

    auth_params, auth_headers = _get_tmdb_auth()
    tmdb_cache = _load_tmdb_cache()
    has_auth = bool(auth_headers.get('Authorization') or auth_params.get('api_key'))

    # Merge base with preprocessed titles
    item = base.merge(pt, on='item_id', how='left')

    # Aggregate directors/writers to pipe-separated strings
    item['director_id_list'] = item['item_id'].apply(lambda x: '|'.join(dir_map.get(int(x), [])))
    item['writer_id_list'] = item['item_id'].apply(lambda x: '|'.join(wri_map.get(int(x), [])))

    tmdb_ids = []
    producer_ids = []
    system_id_lists = []
    production_id_lists = []
    actor_id_lists = []

    for count, (_, r) in enumerate(item.iterrows(), start=1):
        iid = int(r['item_id'])
        t_id = ''
        p_seq = ''
        prov = ''
        comp = ''
        act = ''

        if has_auth:
            imdb_candidates = ml2imdb_all.get(iid, [])
            # Try each IMDb candidate until one yields a TMDB match
            for imdb_id in imdb_candidates:
                data = _fetch_for_imdb(imdb_id, auth_params, auth_headers, tmdb_cache)
                if not data:
                    continue
                if data.get('tmdb_id') is not None:
                    t_id = str(data['tmdb_id'])
                prods = data.get('producers') or []
                if prods and not p_seq:
                    p_seq = '|'.join([str(p.get('id')) for p in prods if p.get('id') is not None])
                if data.get('system_id_list') and not prov:
                    prov = str(data['system_id_list'])
                if data.get('production_id_list') and not comp:
                    comp = str(data['production_id_list'])
                if data.get('actor_id_list') and not act:
                    act = str(data['actor_id_list'])
                if t_id:
                    break

            # Fallback: search by title/year if no tmdb_id found via IMDb
            if not t_id:
                tmdb_found = _find_tmdb_by_title_year(r.get('new_title'), r.get('year'), auth_params, auth_headers)
                if tmdb_found:
                    t_id = str(tmdb_found)
                    details = _fetch_details_for_tmdb_id(tmdb_found, auth_params, auth_headers)
                    prods = details.get('producers') or []
                    if prods and not p_seq:
                        p_seq = '|'.join([str(p.get('id')) for p in prods if p.get('id') is not None])
                    if details.get('system_id_list') and not prov:
                        prov = str(details['system_id_list'])
                    if details.get('production_id_list') and not comp:
                        comp = str(details['production_id_list'])
                    if details.get('actor_id_list') and not act:
                        act = str(details['actor_id_list'])

            # Save cache incrementally every 200 items
            if count % 200 == 0:
                _save_tmdb_cache(tmdb_cache)
                print(f'  Processed {count} items (cache saved)...')

        tmdb_ids.append(t_id)
        producer_ids.append(p_seq)
        system_id_lists.append(prov)
        production_id_lists.append(comp)
        actor_id_lists.append(act)

    if has_auth:
        _save_tmdb_cache(tmdb_cache)

    item['tmdb_id'] = tmdb_ids
    item['producer_id_list'] = producer_ids
    item['system_id_list'] = system_id_lists
    item['production_id_list'] = production_id_lists
    item['actor_id_list'] = actor_id_lists

    # Reorder / select columns
    item = item[['item_id', 'new_title', 'year', 'genres', 'director_id_list', 'writer_id_list', 'tmdb_id', 'producer_id_list', 'system_id_list', 'production_id_list', 'actor_id_list']]
    item = item.rename(columns={'new_title': 'title'})

    # Write with typed header per RecBole atomic file convention
    with open(ITEM_FILE, 'w', encoding='utf-8') as f:
        f.write('item_id:token\ttitle:token\tyear:float\tgenres:token_seq\tdirector_id_list:token_seq\twriter_id_list:token_seq\ttmdb_id:token\tproducer_id_list:token_seq\tsystem_id_list:token_seq\tproduction_id_list:token_seq\tactor_id_list:token_seq\n')
        for _, r in item.iterrows():
            line = [
                str(r['item_id']),
                (str(r['title']) if pd.notna(r['title']) else ''),
                (str(r['year']) if pd.notna(r['year']) else ''),
                (str(r['genres']) if pd.notna(r['genres']) else ''),
                (str(r['director_id_list']) if pd.notna(r['director_id_list']) else ''),
                (str(r['writer_id_list']) if pd.notna(r['writer_id_list']) else ''),
                (str(r['tmdb_id']) if pd.notna(r['tmdb_id']) else ''),
                (str(r['producer_id_list']) if pd.notna(r['producer_id_list']) else ''),
                (str(r['system_id_list']) if pd.notna(r['system_id_list']) else ''),
                (str(r['production_id_list']) if pd.notna(r['production_id_list']) else ''),
                (str(r['actor_id_list']) if pd.notna(r['actor_id_list']) else ''),
            ]
            f.write('\t'.join(line) + '\n')


def _build_inter_file():
    inter = _load_interactions()
    with open(INTER_FILE, 'w', encoding='utf-8') as f:
        f.write('user_id:token\titem_id:token\trating:float\ttimestamp:float\n')
        for _, r in inter.iterrows():
            f.write(f"{int(r['user_id'])}\t{int(r['item_id'])}\t{float(r['rating'])}\t{float(r['timestamp'])}\n")


def _build_user_file():
    # u.user: user|age|gender|occupation|zip
    user = pd.read_csv(
        os.path.join(RAW_DIR, 'u.user'), sep='|', header=None,
        names=['user_id', 'age', 'gender', 'occupation', 'zip'], dtype=str
    )
    user['user_id'] = user['user_id'].astype(int)
    with open(USER_FILE, 'w', encoding='utf-8') as f:
        f.write('user_id:token\tage:float\tgender:token\toccupation:token\tzip:token\n')
        for _, r in user.iterrows():
            line = [
                str(r['user_id']),
                (str(r['age']) if pd.notna(r['age']) else ''),
                (str(r['gender']) if pd.notna(r['gender']) else ''),
                (str(r['occupation']) if pd.notna(r['occupation']) else ''),
                (str(r['zip']) if pd.notna(r['zip']) else ''),
            ]
            f.write('\t'.join(line) + '\n')


def main():
    _build_inter_file()
    _build_item_file()
    _build_user_file()
    print('RecBole dataset generated at:', OUT_DIR)


if __name__ == '__main__':
    main()
