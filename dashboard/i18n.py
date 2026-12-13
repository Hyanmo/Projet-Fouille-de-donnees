"""Presentation-only Chinese/French localization, with stable widget values and keys."""
from functools import lru_cache, wraps
import hashlib
import inspect
import json
from pathlib import Path
import re

import pandas as pd
import streamlit as _st

LANGUAGE_KEY = 'ui_language'
LANGUAGES = {'zh': '中文', 'fr': 'Français'}
CJK = re.compile(r'[\u4e00-\u9fff]')


@lru_cache(maxsize=1)
def catalog():
    pairs = json.loads((Path(__file__).parent / 'locales' / 'fr.json').read_text(encoding='utf-8'),
                       object_pairs_hook=list)
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate translation: {key}')
        result[key] = value
    return result


@lru_cache(maxsize=1)
def phrase_pattern():
    return re.compile('|'.join(re.escape(key) for key in sorted(catalog(), key=len, reverse=True)))


def language():
    return _st.session_state.get(LANGUAGE_KEY, 'zh')


@lru_cache(maxsize=1)
def templates():
    pairs = json.loads((Path(__file__).parent / 'locales' / 'fr_templates.json').read_text(encoding='utf-8'))
    compiled = []
    for source, target in pairs.items():
        parts = re.split(r'(\{\d+\})', source)
        pattern = ''.join('(.*?)' if re.fullmatch(r'\{\d+\}', part) else re.escape(part) for part in parts)
        # Adjacent dimension and group placeholders require an explicit boundary.
        if source.startswith('{0}{1}'):
            pattern = pattern.replace('(.*?)(.*?)', '(品类|客户州)(.*?)', 1)
        compiled.append((re.compile(pattern), target))
    return compiled


def translate(text, lang=None):
    """Translate display text, including numeric report templates, without rounding."""
    if not isinstance(text, str) or (lang or language()) == 'zh':
        return text
    if text in catalog():
        return catalog()[text]
    if '\n' in text:
        return '\n'.join(translate(line, 'fr') for line in text.split('\n'))
    for pattern, target in templates():
        match = pattern.fullmatch(text)
        if match:
            return target.format(*(translate(value, 'fr') for value in match.groups()))
    # Markdown prefixes are structure, not translatable report content.
    match = re.match(r'^(#{1,6} |[-*] |\d+\. )(.*)$', text)
    if match:
        return match[1] + translate(match[2], 'fr')
    return phrase_pattern().sub(lambda match: catalog()[match.group()], text)


def display_frame(frame, lang=None):
    """Translate a copy; preserve source columns, numeric dtypes and indexes."""
    if not isinstance(frame, pd.DataFrame) or (lang or language()) == 'zh':
        return frame
    result = frame.copy()
    result.columns = [translate(value, lang) for value in result.columns]
    for column in result:
        if result[column].dtype == object or isinstance(result[column].dtype, pd.CategoricalDtype):
            result[column] = result[column].map(lambda value: translate(value, lang))
    return result


def localize_figure(fig, lang=None):
    """Translate visible Plotly text without touching x/y/customdata used for selection."""
    if (lang or language()) == 'zh':
        return fig
    fig = type(fig)(fig)
    def walk(value, key=''):
        if isinstance(value, dict):
            return {k: walk(v, k) for k, v in value.items()}
        if key in ('text', 'ticktext', 'labels', 'x', 'y') and hasattr(value, '__iter__') and not isinstance(value, (str, dict)):
            return [translate(v, lang) for v in value]
        if isinstance(value, str) and key in ('text', 'name', 'hovertemplate', 'title'):
            return translate(value, lang)
        return value
    fig.update(walk(fig.to_plotly_json()), overwrite=True)
    return fig


def language_selector():
    _st.sidebar.selectbox('语言 / Langue', list(LANGUAGES), format_func=LANGUAGES.get,
                         key=LANGUAGE_KEY)


class LocalizedStreamlit:
    """Explicit adapter, not a global Streamlit monkey patch.

    Widget labels are localized, while option values stay canonical. Stable keys
    let language changes preserve filters. Raw JSON/code remain auditable.
    """
    TEXT = {'title', 'header', 'subheader', 'caption', 'markdown', 'text', 'write',
            'info', 'warning', 'error', 'success', 'metric', 'toast', 'spinner',
            'expander', 'popover', 'dialog'}
    WIDGETS = {'button', 'download_button', 'radio', 'selectbox', 'multiselect',
               'checkbox', 'toggle', 'text_area', 'text_input', 'number_input',
               'slider', 'date_input'}
    CONTAINERS = {'container', 'expander', 'popover', 'empty', 'form'}

    def __init__(self, target):
        self.target = target

    def __enter__(self):
        self.target.__enter__()
        return self

    def __exit__(self, *args):
        return self.target.__exit__(*args)

    def __getattr__(self, name):
        original = getattr(self.target, name)
        if name == 'sidebar':
            return type(self)(original)
        if name not in self.TEXT | self.WIDGETS | self.CONTAINERS | {
                'columns', 'tabs', 'dataframe', 'table', 'set_page_config', 'cache_data'}:
            return original

        @wraps(original)
        def localized(*args, **kwargs):
            args = list(args)
            if name in self.WIDGETS:
                # Key derives from source location and canonical label, never language.
                if 'key' not in kwargs:
                    caller = inspect.currentframe().f_back
                    identity = f'{Path(caller.f_code.co_filename).name}:{caller.f_lineno}:{name}:{args[0] if args else kwargs.get("label", "")}'
                    kwargs['key'] = 'i18n_' + hashlib.sha256(identity.encode()).hexdigest()[:16]
                if name in {'radio', 'selectbox', 'multiselect'}:
                    formatter = kwargs.get('format_func', str)
                    current_language = language()
                    kwargs['format_func'] = lambda value: translate(formatter(value), current_language)
                # Free-text defaults can be translated; never translate submitted text.
                if name in {'text_area', 'text_input'} and 'value' in kwargs:
                    kwargs['value'] = translate(kwargs['value'])
                if args:
                    args[0] = translate(args[0])
                for key in ('label', 'help', 'placeholder'):
                    if key in kwargs:
                        kwargs[key] = translate(kwargs[key])
            elif name == 'tabs':
                args[0] = [translate(value) for value in args[0]]
            elif name in {'dataframe', 'table'}:
                if args:
                    args[0] = display_frame(args[0])
            elif name == 'set_page_config':
                if 'page_title' in kwargs:
                    kwargs['page_title'] = translate(kwargs['page_title'])
            elif name == 'cache_data':
                if isinstance(kwargs.get('show_spinner'), str):
                    kwargs['show_spinner'] = translate(kwargs['show_spinner'])
            elif name in self.TEXT:
                args = [translate(value) if isinstance(value, str) else value for value in args]
                for key in ('body', 'label', 'help'):
                    if key in kwargs:
                        kwargs[key] = translate(kwargs[key])
            result = original(*args, **kwargs)
            if name in {'columns', 'tabs'}:
                return [type(self)(item) for item in result]
            if name in self.CONTAINERS:
                return type(self)(result)
            return result
        return localized


st = LocalizedStreamlit(_st)
