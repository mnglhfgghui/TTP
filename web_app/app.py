"""
Production Flask app — загружает модели с HuggingFace Hub.
Deploy: Render.com  |  Frontend: Cloudflare Pages
"""
import os, sys, json, base64, io, re, threading, time, uuid
import numpy as np
from collections import deque
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ── Пути ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, 'models_cache')
UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static'),
    static_url_path='/static'
)

CORS(app, resources={r"/api/*": {"origins": "*"}})

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

EMOTIONS      = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
EMOTION_EMOJI = {
    'Angry': '😠', 'Disgust': '🤢', 'Fear': '😨',
    'Happy': '😊', 'Neutral': '😐', 'Sad': '😢', 'Surprise': '😲'
}
ALLOWED_EXT = {'png', 'jpg', 'jpeg', 'gif', 'wav', 'mp3', 'ogg', 'webm'}

# ── Взвешенные ключевые СТЕМЫ (префикс_слова, вес) ───────────────────────────
# Используем стемы (без окончаний) чтобы покрыть все падежи/времена/род русского языка.
# Матчинг по границам слова: "грустн" ловит «грустно/грустный/грустая/грустить».
TEXT_KEYWORDS_W = {
    'Angry': [
        # — Сильный гнев / агрессия (русский) —
        ('ненавиж', 3.0), ('ненавист', 2.8), ('убью', 3.0), ('убить', 2.5),
        ('терпеть не могу', 3.0), ('сил моих нет', 2.5), ('достало', 2.2),
        ('злост', 2.0), ('гнев', 2.0), ('ярост', 2.5), ('бешен', 2.5),
        ('беси', 2.0), ('взбеш', 2.5), ('взорвусь', 2.5), ('взорваться от', 2.0),
        ('злюсь', 2.0), ('зло берёт', 2.5), ('злой', 1.8), ('злая', 1.8),
        ('злые', 1.5), ('злоба', 2.0), ('обозлён', 2.2), ('обозлил', 2.2),
        ('разозлил', 2.5), ('разъярён', 2.5), ('возмущ', 2.0), ('негодова', 2.2),
        ('негоду', 2.2), ('гневаюсь', 2.5),
        # — Раздражение —
        ('раздража', 1.7), ('бесит', 2.0), ('бесят', 2.0),
        ('заколеба', 2.2), ('задолба', 2.5), ('задрал', 2.2), ('задрали', 2.2),
        ('достал', 2.0), ('доставал', 1.8), ('обрыдл', 2.0), ('осточертел', 2.5),
        ('агресси', 1.5), ('агрессивн', 1.7), ('нервиру', 1.5), ('нервы сдают', 2.5),
        ('бесконечно бесит', 2.8), ('сводит с ума', 2.3), ('доведёт до бел', 2.5),
        ('терпение лопну', 2.5), ('кипит во мне', 2.3), ('киплю от', 2.3),
        # — Хамство / конфликт —
        ('обнагле', 2.0), ('наглец', 2.0), ('хам', 1.8), ('сволоч', 2.5),
        ('подлец', 2.0), ('мудак', 2.5), ('дурак', 1.8), ('идиот', 2.0),
        ('придурок', 2.0), ('дебил', 2.5), ('кретин', 2.2), ('сука', 2.5),
        ('тупой', 1.8), ('тупица', 2.0), ('мерзав', 2.2),
        # — Мат как сильный сигнал гнева —
        ('пиздец', 2.2), ('блять', 1.8), ('блядь', 1.8), ('сук', 1.7),
        ('нахуй', 2.0), ('охуел', 2.2), ('охуевш', 2.2), ('бесит блин', 2.5),
        # — Жалобы / агрессивные приказы —
        ('замолч', 2.0), ('заткнись', 2.5), ('отвали', 2.2), ('убирайся', 2.5),
        ('пошёл вон', 2.7), ('пошла вон', 2.7), ('пошли вы', 2.5),
        ('катись', 2.2), ('убирайтесь', 2.5),
        # — Английский: сильный гнев —
        ('hate', 2.5), ('hated', 2.0), ('rage', 2.5), ('raging', 2.5),
        ('furious', 2.8), ('angry', 2.0), ('mad', 1.5), ('madness', 1.5),
        ('pissed', 2.2), ('pissed off', 2.7), ('piss me off', 2.7),
        ('irritat', 1.7), ('annoy', 1.7), ('annoying', 2.0),
        ("can't stand", 3.0), ('cannot stand', 3.0), ('fed up', 2.5),
        ('outraged', 2.5), ('outrage', 2.5), ('hostile', 2.0), ('hostility', 2.0),
        ('resent', 2.0), ('disgusted at', 2.0), ('livid', 2.5), ('seething', 2.5),
        ('grr', 1.5), ('ugh', 1.0), ('damn it', 2.0), ('screw you', 2.5),
        ('shut up', 2.0), ('go away', 1.8), ('back off', 2.0),
        ('wtf', 1.8), ('what the hell', 2.0), ('what the fuck', 2.5),
        ('fuck', 2.0), ('asshole', 2.5), ('bastard', 2.2), ('jerk', 1.8),
        ('idiot', 1.8), ('stupid', 1.5), ('moron', 2.0),
    ],
    'Disgust': [
        # — Отвращение (русский) —
        ('омерзитель', 2.5), ('отвратитель', 2.5), ('отврат', 2.0),
        ('мерзк', 2.0), ('мерзост', 2.5), ('гадост', 2.0), ('гадк', 2.0),
        ('тошни', 2.2), ('тошнит', 2.5), ('от этого тошнит', 2.8),
        ('меня вырва', 2.8), ('блева', 2.5), ('блюёт', 2.5),
        ('противн', 2.0), ('противно смотреть', 2.5),
        ('отвращ', 2.5), ('омерзение', 2.5),
        ('фу ', 1.5), ('фу как', 2.0), ('фуу', 1.8),
        ('гнусн', 2.2), ('брезг', 2.0), ('брезгую', 2.5),
        ('воня', 2.0), ('вонюч', 2.2), ('воняет', 2.2),
        ('пакостн', 2.0), ('гнильё', 2.2), ('гниль', 2.0),
        ('грязн', 1.5), ('грязищ', 1.8), ('помои', 2.0),
        ('тухл', 2.2), ('протухш', 2.2),
        ('бяка', 1.5), ('каке', 1.5), ('фигов', 1.5),
        ('омерзение', 2.5), ('гадюк', 1.8),
        # — Английский —
        ('disgust', 2.5), ('disgusted', 2.5), ('gross', 2.0), ('grossed out', 2.5),
        ('nasty', 2.0), ('nastier', 2.0), ('revolt', 2.5), ('revolting', 2.5),
        ('horrible', 1.5), ('awful', 1.5), ('yuck', 2.0), ('yucky', 2.0),
        ('eww', 2.0), ('ewww', 2.2), ('ick', 1.8), ('icky', 1.8),
        ('repuls', 2.5), ('vile', 2.5), ('stink', 1.8), ('stinky', 1.8),
        ('rotten', 2.0), ('foul', 2.0), ('sickening', 2.5), ('makes me sick', 2.8),
        ('throw up', 2.5), ('puke', 2.5), ('vomit', 2.5), ('repugnant', 2.5),
        ('nauseat', 2.5), ('gag', 1.5), ('barf', 2.2),
    ],
    'Fear': [
        # — Страх / тревога (русский) —
        ('ужас', 2.0), ('ужасно', 1.8), ('какой ужас', 2.5),
        ('бою', 2.0), ('боюсь', 2.5), ('боит', 2.0), ('боялся', 2.0),
        ('страх', 2.0), ('страшно', 2.2), ('страшн', 2.0),
        ('паник', 2.5), ('паникую', 2.7), ('паничес', 2.5),
        ('запаниковал', 2.7),
        ('пуга', 1.8), ('пугает', 2.0), ('испуг', 2.2), ('испугался', 2.5),
        ('напуган', 2.5),
        ('дрож', 1.8), ('трясу', 2.2), ('трясёт от страха', 2.8),
        ('тревог', 1.7), ('тревожн', 1.8), ('опаса', 1.5), ('опасност', 1.7),
        ('нервнича', 1.5), ('беспоко', 1.3), ('беспокоит', 1.5),
        ('волну', 1.3), ('волнуюсь', 1.5),
        ('жутк', 2.0), ('жуть', 2.2), ('кошмар', 2.5), ('кошмарн', 2.2),
        ('фобия', 2.5), ('фобии', 2.5),
        ('мурашки', 2.0), ('мороз по коже', 2.5), ('волосы дыбом', 2.5),
        ('сердце в пятки', 2.7), ('душа в пятки', 2.7), ('ни жив ни мертв', 2.5),
        ('боюсь до смерти', 2.8), ('умираю от страха', 2.8),
        ('как-то страшно', 2.0), ('хоть бы', 1.5),
        ('обеспокоен', 1.8), ('встревожен', 2.0),
        # — Английский —
        ('terrif', 3.0), ('terror', 2.5), ('terrified', 3.0),
        ('horrif', 2.5), ('horror', 2.0), ('scared', 2.5), ('scary', 2.0),
        ('scary as hell', 2.8), ('afraid', 2.0), ('fearful', 2.2),
        ('fear', 2.0), ('panic', 2.5), ('panicked', 2.7), ('panicking', 2.7),
        ('anxious', 2.0), ('anxiety', 2.0), ('worried', 1.8),
        ('worry', 1.5), ('dread', 2.5), ('dreading', 2.5),
        ('phobia', 2.0), ('phobic', 2.0),
        ('nightmare', 2.0), ('haunt', 2.0), ('spooked', 2.2),
        ('jumpy', 2.0), ('shaking', 2.0), ('freaking out', 2.5), ('freak out', 2.3),
        ('scared to death', 2.8), ('petrified', 2.7), ('chills', 1.8),
        ('on edge', 2.0), ('uneasy', 1.7),
    ],
    'Happy': [
        # — Сильное счастье / восторг (русский) —
        ('счастлив', 2.5), ('счасть', 2.5), ('счастье', 2.7),
        ('радуюсь', 2.5), ('обрадовал', 2.0), ('обрадова', 2.0),
        ('радост', 2.0), ('радо', 1.8), ('рад', 1.8), ('рада', 1.8),
        ('ликую', 3.0), ('ликование', 3.0),
        ('в восторге', 2.7), ('восторг', 2.5), ('восторжен', 2.5),
        ('обожа', 2.2), ('обожаю', 2.5),
        ('улыба', 1.8), ('улыбаюсь', 2.0), ('хохоч', 2.2), ('смеюсь', 2.0),
        ('весел', 1.8), ('весело', 2.0), ('веселье', 2.2),
        ('замечатель', 1.8), ('прекрасн', 1.8), ('прекрасно', 2.0),
        ('великолепн', 2.0), ('восхитительн', 2.5), ('очарова', 2.0),
        ('наслажд', 1.8), ('наслаждаюсь', 2.2), ('блажен', 2.5),
        # — Энтузиазм / жаргон —
        ('кайф', 2.0), ('кайфую', 2.5), ('ура', 2.0), ('урааа', 2.5),
        ('люблю', 1.5), ('любимый', 1.7), ('обожаемый', 2.0),
        ('отличн', 1.5), ('отлично', 1.8), ('классн', 1.5), ('круто', 1.5),
        ('крутяк', 2.0), ('супер', 1.5), ('супер-пупер', 2.0),
        ('здорово', 1.5), ('здоровский', 1.5), ('радуж', 1.5),
        ('доволен', 1.8), ('довольна', 1.8), ('довольный', 1.5),
        ('праздни', 1.5), ('праздник', 1.5),
        ('кайфо', 2.0), ('зашибис', 2.0), ('волшебн', 1.8),
        ('божественн', 2.2), ('фантастич', 2.0), ('сказочн', 1.8),
        # — Идиомы счастья —
        ('на седьмом неб', 2.8), ('от радости прыга', 2.8), ('душа поёт', 2.5),
        ('в самом расцвете', 1.8), ('бабочки в живот', 2.5),
        ('окрылен', 2.2), ('окрылил', 2.2),
        # — Английский —
        ('ecstatic', 3.0), ('thrilled', 2.5), ('thrilling', 2.0),
        ('delight', 2.5), ('delighted', 2.5), ('delightful', 2.3),
        ('joyful', 2.5), ('joy', 2.0), ('joyous', 2.5),
        ('happy', 2.5), ('happi', 2.5), ('happiness', 2.7),
        ('excit', 2.0), ('excited', 2.2), ('exciting', 2.0),
        ('fantastic', 2.0), ('wonderful', 2.0), ('marvelous', 2.2),
        ('awesome', 1.7), ('amazing', 1.7), ('great', 1.0), ('greatest', 1.5),
        ('love it', 2.2), ('love you', 2.2), ('lovely', 1.7),
        ('adore', 2.2), ('cherish', 2.0),
        ('yay', 2.0), ('yayy', 2.2), ('yippee', 2.5),
        ('overjoyed', 3.0), ('cheerful', 2.0), ('cheery', 1.8),
        ('blessed', 1.8), ('grateful', 1.8), ('thankful', 1.8),
        ('best day', 2.5), ('feel great', 2.0), ('feel good', 1.7),
        ('on top of the world', 2.7), ('over the moon', 2.7),
        ('woohoo', 2.5), ('hooray', 2.3), ('haha', 1.8), ('lol', 1.0),
        ('smile', 1.5), ('smiling', 1.7), ('laugh', 1.5), ('laughing', 1.8),
        ('proud', 1.7), ('content', 1.5), ('satisfied', 1.5),
    ],
    'Sad': [
        # — Сильная грусть / отчаяние (русский) —
        ('плач', 2.5), ('плачу', 2.7), ('плакала', 2.5), ('плакать', 2.3),
        ('рыда', 3.0), ('рыдаю', 3.0), ('рыдала', 3.0),
        ('горе', 2.5), ('горюю', 2.7), ('горестно', 2.5),
        ('опустош', 2.5), ('опустошён', 2.7), ('опустошена', 2.7),
        ('безнадеж', 2.5), ('безнадёж', 2.5), ('безнадёжно', 2.7),
        ('несчаст', 2.5), ('несчастн', 2.5), ('несчастье', 2.7),
        ('уныни', 2.2), ('уныл', 2.0), ('уныло', 2.2),
        ('грустн', 2.0), ('грусть', 2.2), ('грущ', 2.2), ('грустить', 2.0),
        ('печаль', 2.0), ('печальн', 2.0), ('печально', 2.2),
        ('тоск', 2.0), ('тоскую', 2.2), ('тоска зелён', 2.5),
        ('расстро', 2.0), ('расстроен', 2.2), ('расстроилась', 2.2),
        ('депрес', 2.5), ('депрессия', 2.7), ('депрессивн', 2.5),
        ('одинок', 2.2), ('одиночеств', 2.5),
        ('скуча', 1.5), ('скучаю', 1.8),
        ('плохо', 1.0), ('мне плохо', 2.0), ('так плохо', 2.3),
        ('жаль', 1.5), ('очень жаль', 2.0), ('сожале', 1.5),
        ('тяжело на душ', 2.5), ('тяжело на сердце', 2.5),
        ('боль', 1.5), ('болит душа', 2.5), ('душа болит', 2.5),
        ('страда', 2.0), ('страдаю', 2.3), ('страдание', 2.3),
        ('хандр', 2.0), ('мрачн', 1.8), ('паршив', 2.0),
        ('хочу плакать', 2.5), ('хочется плакать', 2.5),
        ('слёзы', 2.0), ('слезы', 2.0), ('в слезах', 2.5),
        ('умер', 1.5), ('смерть', 1.5), ('похорон', 1.8),
        ('всё пропало', 2.5), ('всё кончено', 2.5),
        ('жизнь не мила', 2.7), ('руки опускают', 2.5),
        ('как в воду опущ', 2.5), ('кошки на душе скребу', 2.7),
        ('сердце разрыв', 2.7), ('душа разрыв', 2.7),
        ('света белого не вижу', 2.7), ('небо в овчинку', 2.5),
        ('тяжело', 1.3), ('нелегко', 1.3), ('грустить', 2.0),
        ('пуст внутри', 2.5), ('пустота внутри', 2.5),
        ('никому не нужен', 2.7), ('никому не нужна', 2.7),
        ('хочу умер', 2.8), ('бессмысленн', 2.0),
        # — Английский —
        ('devastat', 3.0), ('heartbrok', 3.0), ('heartbreak', 3.0),
        ('miserable', 2.5), ('misery', 2.3),
        ('depress', 2.5), ('depressed', 2.7), ('depression', 2.5),
        ('cry', 2.0), ('crying', 2.5), ('cried', 2.3),
        ('tears', 2.0), ('in tears', 2.5), ('weep', 2.5), ('weeping', 2.5),
        ('sad', 2.0), ('saddened', 2.2), ('sadness', 2.2),
        ('lonely', 2.2), ('loneliness', 2.5), ('alone', 1.5),
        ('unhappy', 2.0), ('gloomy', 2.0), ('glum', 1.8), ('blue', 1.3),
        ('feeling blue', 2.3), ('disappoint', 2.0), ('disappointed', 2.2),
        ('hopeless', 2.5), ('hopelessness', 2.5),
        ('grief', 2.5), ('grieving', 2.7), ('sorrow', 2.5), ('sorrowful', 2.5),
        ('mourn', 2.5), ('mourning', 2.5),
        ('broken', 1.8), ('broken inside', 2.5), ('shattered', 2.5),
        ('empty inside', 2.5), ('feel empty', 2.3), ('feel nothing', 2.2),
        ('want to die', 2.8), ('wish i was dead', 2.8),
        ('no one cares', 2.7), ('nobody cares', 2.7),
        ('hate myself', 2.7), ('hate my life', 2.7),
        ('sucks', 1.5), ('this sucks', 1.8), ('terrible day', 2.0),
        ('worst day', 2.3), ('rough day', 1.8),
        ('aching', 1.8), ('hurts', 1.5), ('hurt', 1.3),
    ],
    'Surprise': [
        # — Удивление / шок (русский) —
        ('вот это да', 2.5), ('ничего себе', 2.5), ('в шоке', 2.7),
        ('офиге', 2.2), ('охрене', 2.5), ('охренеть', 2.7),
        ('обалде', 2.2), ('обалдеть', 2.5), ('опа', 1.5), ('опана', 1.8),
        ('шок', 2.0), ('шокирован', 2.5),
        ('удивл', 2.0), ('удивил', 2.0), ('удивит', 2.0),
        ('неожидан', 2.0), ('неожиданно', 2.2),
        ('не может быть', 2.5), ('не верю', 2.0), ('не верится', 2.0),
        ('ого', 1.8), ('огого', 2.2), ('ох', 1.0), ('ёлки', 1.5),
        ('ёлки-палки', 2.0), ('вау', 2.0), ('вах', 2.0),
        ('ух ты', 2.0), ('ух ты как', 2.3), ('батюшки', 2.0),
        ('мать честная', 2.2), ('божеж ты мой', 2.3),
        ('охренеть как', 2.5), ('охренитель', 2.5),
        ('что за', 1.5), ('как такое возможно', 2.5),
        ('первый раз вижу', 2.0), ('никогда такого не', 2.0),
        ('сюрприз', 2.0), ('сюрпризи', 2.0), ('изумл', 2.2),
        ('поражает', 2.0), ('поражён', 2.2), ('поразит', 2.0),
        ('челюсть отвалил', 2.7),
        # — Английский —
        ('astonish', 2.5), ('astonished', 2.5), ('astound', 2.5),
        ('astounded', 2.5), ('shock', 2.0), ('shocked', 2.5), ('shocking', 2.3),
        ('wow', 2.5), ('woww', 2.5), ('omg', 2.0), ('oh my god', 2.3),
        ('oh my', 1.8), ('no way', 2.5), ('no waaay', 2.7),
        ('unbeliev', 2.5), ('unbelievable', 2.5),
        ('incredible', 2.0), ('incredibly', 1.5),
        ('mind-blow', 3.0), ('mindblow', 3.0), ('mind blown', 3.0),
        ('unexpected', 2.0), ('surpris', 2.0), ('surprised', 2.2),
        ('jaw-dropping', 3.0), ('jaw dropped', 2.8),
        ('whoa', 2.0), ('woah', 2.0), ('whoaa', 2.2),
        ('holy cow', 2.3), ('holy shit', 2.5), ('holy moly', 2.3),
        ('cannot believe', 2.5), ("can't believe", 2.5),
        ('what?', 1.5), ('seriously?', 1.8), ('really?', 1.5),
        ('say what', 2.0), ('out of nowhere', 2.2),
    ],
    'Neutral': [
        ('нормально', 1.0), ('нормик', 1.0), ('окей', 1.0), ('ок', 1.0),
        ('ладно', 1.0), ('понятно', 1.0), ('ясно', 1.0),
        ('обычно', 1.0), ('обыденно', 1.0), ('стандартно', 1.0),
        ('никак', 1.0), ('средне', 1.0), ('так себе', 1.2),
        ('сойдёт', 1.0), ('пойдёт', 1.0),
        ('okay', 1.0), ('ok', 1.0), ('fine', 1.0), ('alright', 1.0),
        ('all right', 1.0), ('whatever', 1.0), ('meh', 1.2),
        ('so-so', 1.0), ('so so', 1.0), ('not bad', 1.0),
        ('as usual', 1.0), ('nothing special', 1.0), ('nothing much', 1.0),
        ('average', 1.0), ('regular', 1.0), ('normal', 1.0),
    ],
}

# ── Контекстные ФРАЗЫ (полные обороты — даём больший вес, чем отдельным словам)
# Эти выражения почти однозначно говорят о состоянии говорящего.
TEXT_CONTEXT_PHRASES = {
    'Sad': [
        ('у меня нет сил', 2.5), ('опустились руки', 2.5),
        ('всё бессмысленно', 2.7), ('жизнь не имеет смысла', 3.0),
        ('я устал от всего', 2.5), ('я устала от всего', 2.5),
        ('не вижу выхода', 2.7), ('никто не понимает', 2.3),
        ('мне так одиноко', 2.5), ('я разочаров', 2.2),
        ('меня бросил', 2.5), ('меня кинул', 2.5), ('меня предал', 2.5),
        ('i feel empty', 2.5), ('i give up', 2.5), ('no point anymore', 2.7),
        ('nothing matters', 2.5), ('lost everything', 2.7),
        ('feel like crying', 2.5), ('want to disappear', 2.7),
    ],
    'Happy': [
        ('лучший день', 2.5), ('самый счастливый', 2.7),
        ('я в восторге', 2.7), ('меня переполняет', 2.0),
        ('я обрел', 2.0), ('я нашёл своё', 2.3), ('мечта сбылась', 2.7),
        ('всё получилось', 2.0), ('у меня всё хорошо', 1.8),
        ('я люблю свою жизнь', 2.5), ('обожаю свою работу', 2.0),
        ('best day of my life', 3.0), ('dream come true', 2.7),
        ('couldn\'t be happier', 2.7), ('life is good', 1.8),
        ('i feel amazing', 2.5), ('i love my life', 2.5),
        ('made my day', 2.5),
    ],
    'Angry': [
        ('я взбешён', 2.7), ('я в ярости', 2.8),
        ('сил больше нет терпеть', 2.7), ('хватит с меня', 2.5),
        ('меня всё бесит', 2.7), ('ненавижу всё это', 2.8),
        ('как меня это бесит', 2.7), ('пошли к чёрту', 2.5),
        ('hate this so much', 2.7), ('makes me furious', 2.7),
        ('done with this', 2.3), ('had enough', 2.3),
        ('lost my patience', 2.5),
    ],
    'Fear': [
        ('я очень боюсь', 2.7), ('боюсь до ужаса', 2.8),
        ('меня трясёт', 2.5), ('я в панике', 2.8),
        ('сердце колотится от страха', 2.8),
        ('не могу спать от страха', 2.7),
        ('i\'m scared', 2.5), ('i am scared', 2.5),
        ('scared to death', 2.8), ('having a panic attack', 2.8),
        ('worried sick', 2.5), ('can\'t sleep', 1.5),
    ],
    'Disgust': [
        ('меня от этого тошнит', 2.8), ('это просто омерзительно', 2.7),
        ('как же это противно', 2.5), ('меня сейчас вырвет', 2.8),
        ('makes me sick', 2.7), ('want to throw up', 2.8),
        ('absolutely disgusting', 2.8), ('grosses me out', 2.7),
    ],
    'Surprise': [
        ('я в полном шоке', 2.8), ('просто не верю', 2.5),
        ('не ожидал такого', 2.5), ('не ожидала такого', 2.5),
        ('как такое возможно', 2.5), ('такого ещё не видел', 2.5),
        ('такого ещё не видела', 2.5),
        ('did not see that coming', 2.7), ('blew my mind', 2.8),
        ('out of left field', 2.3),
    ],
}

# ── Маркеры сарказма (инвертируют ПОЗИТИВНЫЕ слова в негатив) ───────────────
_SARCASM_MARKERS = [
    'ну да конечно', 'ага конечно', 'ну прям', 'ну ваще', 'ну ага',
    'как же', 'как-же', 'жесть просто', 'ну-ну',
    'yeah right', 'sure thing', 'oh great', 'just great', 'great just great',
    'lovely just lovely', '/s', 'as if', 'right...',
]

# Слова-отрицания (рядом с ключевым словом инвертируют смысл)
_NEGATIONS = {'не', 'нет', 'ни', 'без', 'никогда', 'никак', 'нисколько',
              'нихуя', 'вовсе', 'отнюдь',
              'no', 'not', 'never', 'neither', 'nor', 'none',
              "don't", "doesn't", "didn't", "won't", "can't", "cannot",
              "couldn't", "wouldn't", "shouldn't", "isn't", "aren't", "wasn't"}

# Усилители — множители веса перед ключевым словом.
_INTENSIFIERS = {
    # Сильные
    'очень': 1.6, 'крайне': 1.8, 'невероятно': 1.8, 'безумно': 1.8,
    'чертовски': 1.7, 'жутко': 1.7, 'ужасно': 1.6, 'абсолютно': 1.6,
    'совершенно': 1.5, 'дико': 1.6, 'охуенно': 1.7, 'пиздец': 1.8,
    'полностью': 1.4, 'максимально': 1.5, 'сильно': 1.4, 'реально': 1.3,
    'really': 1.4, 'very': 1.4, 'extremely': 1.8, 'incredibly': 1.7,
    'super': 1.5, 'totally': 1.5, 'absolutely': 1.6, 'so': 1.3,
    'damn': 1.4, 'freaking': 1.5, 'utterly': 1.7,
    # Ослабители
    'немного': 0.5, 'слегка': 0.5, 'чуть': 0.6, 'чуточку': 0.5,
    'едва': 0.5, 'возможно': 0.6, 'наверное': 0.7, 'может': 0.7,
    'a bit': 0.6, 'slightly': 0.5, 'somewhat': 0.6, 'maybe': 0.7,
    'kinda': 0.6, 'sort of': 0.6,
}

_NEGATION_SWAP = {
    'Happy': 'Sad', 'Sad': 'Happy',
    'Angry': 'Neutral', 'Fear': 'Neutral',
    'Disgust': 'Neutral', 'Surprise': 'Neutral', 'Neutral': 'Neutral',
}

# Эмодзи → эмоция с весом
_EMOJI_MAP = {
    'Happy':    {'😊','😀','😁','😂','🤣','😃','😄','😅','😆','😍','🥰','❤','💕','💖','😘','🥳','🤩','😎','👍','🙌','🎉'},
    'Sad':      {'😢','😭','😞','😔','😟','😩','😫','😪','💔','🥺','😿','☹','🙁'},
    'Angry':    {'😠','😡','🤬','👿','💢','😤'},
    'Fear':     {'😨','😱','😰','😖','😬','🫨'},
    'Surprise': {'😲','😯','😮','🤯','😳','😦','😧'},
    'Disgust':  {'🤢','🤮','😖','😒','🙄'},
}

# Регекс для нормализации повторов: "крутоооо" → "крутоо"; "!!!!" → "!!"
_RE_REPEATS = re.compile(r'(.)\1{2,}')
# Чистка пунктуации внутри слов
_RE_WORD_BOUNDARY_BASE = r'(?<![A-Za-zА-Яа-яЁё])'  # русский алфавит исключаем как «соседнюю букву»


def _normalize_text(text: str) -> str:
    """Снижает шум: повторы букв, нормализует ё→е оставляем как есть (стемы покрывают оба варианта)."""
    return _RE_REPEATS.sub(r'\1\1', text.lower())


def _count_phrase(text: str, phrase: str) -> list[int]:
    """Возвращает все позиции вхождения phrase с учётом границ слова (для непустых букв)."""
    # Если фраза начинается/заканчивается на букву — границы слова, иначе обычный поиск.
    is_letter_start = phrase[0].isalpha()
    is_letter_end = phrase[-1].isalpha()
    pattern = re.escape(phrase)
    if is_letter_start:
        pattern = _RE_WORD_BOUNDARY_BASE + pattern
    if is_letter_end:
        # для стемов — допускаем продолжение буквами (окончания), но не «склейку» с предыдущим словом
        pattern = pattern + r'[А-Яа-яЁёA-Za-z]*'
    try:
        return [m.start() for m in re.finditer(pattern, text)]
    except re.error:
        return [i for i in range(len(text)) if text.startswith(phrase, i)]


_FIRST_PERSON_RU = {'я', 'мне', 'меня', 'мой', 'моя', 'моё', 'мои', 'у меня'}
_FIRST_PERSON_EN = {'i', "i'm", "im", 'me', 'my', 'mine', "i've", "i'll", "i'd", 'we', "we're"}


def _detect_sarcasm(text_norm: str) -> bool:
    return any(m in text_norm for m in _SARCASM_MARKERS)


def _split_sentences(text: str) -> list[str]:
    """Грубое разбиение на предложения — для оценки контекста (отрицание не должно
    «перелетать» через точку или союз)."""
    parts = re.split(r'[.!?…\n]+|\bно\b|\bоднако\b|\bхотя\b|\bbut\b|\bhowever\b', text)
    return [p.strip() for p in parts if p.strip()]


def analyze_text_emotion(text: str) -> dict:
    """Анализ эмоций: стемы + контекстные фразы + сарказм + отрицания + усилители +
    эмодзи + capslock + первое лицо. Считает по предложениям, потом агрегирует."""
    if not text or not text.strip():
        return {e: (100.0 if e == 'Neutral' else 0.0) for e in EMOTIONS}

    raw = text.strip()
    text_norm = _normalize_text(raw)
    scores = {e: 0.0 for e in EMOTIONS}

    # ── Эмодзи: явный сигнал, бонус 1.6 за каждое вхождение ──────────────────
    for emo, glyphs in _EMOJI_MAP.items():
        for g in glyphs:
            if g and g in raw:
                scores[emo] += 1.6 * raw.count(g)

    # ── Глобальные сигналы интенсивности ────────────────────────────────────
    exclam   = raw.count('!')
    question = raw.count('?')
    letters  = [c for c in raw if c.isalpha()]
    caps_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0
    intensity_global = (
        1.0
        + min(0.4, exclam * 0.05)
        + (0.3 if caps_ratio > 0.6 and len(letters) > 4 else 0.0)
        - min(0.15, question * 0.05)  # вопросы — менее эмоциональны
    )
    intensity_global = max(0.6, intensity_global)

    is_sarcastic = _detect_sarcasm(text_norm)

    # ── Контекстные фразы (поверх стемов — даём дополнительный вес) ──────────
    for emo, phrases in TEXT_CONTEXT_PHRASES.items():
        for phrase, weight in phrases:
            count = text_norm.count(phrase)
            if count:
                scores[emo] += weight * count * intensity_global

    # ── Стемы по предложениям ───────────────────────────────────────────────
    sentences = _split_sentences(text_norm) or [text_norm]
    for sent in sentences:
        for emotion, kw_list in TEXT_KEYWORDS_W.items():
            for phrase, weight in kw_list:
                positions = _count_phrase(sent, phrase)
                if not positions:
                    continue
                for pos in positions:
                    prefix = sent[:pos].rstrip()
                    prefix_tokens = re.findall(r"[a-zа-яёA-ZА-ЯЁ']+", prefix)
                    near = prefix_tokens[-3:]
                    wider = prefix_tokens[-6:]

                    # Усилители: умножаем (поддержка биграмм)
                    mult = 1.0
                    for tok in near:
                        if tok in _INTENSIFIERS:
                            mult *= _INTENSIFIERS[tok]
                    if len(near) >= 2:
                        bigram = near[-2] + ' ' + near[-1]
                        if bigram in _INTENSIFIERS:
                            mult *= _INTENSIFIERS[bigram]

                    # First-person boost: «я» / «I» рядом — это про говорящего
                    if any(t in _FIRST_PERSON_RU or t in _FIRST_PERSON_EN for t in wider):
                        mult *= 1.25

                    # Отрицание (в пределах того же предложения)
                    negated = any(tok in _NEGATIONS for tok in near)
                    add = weight * mult * intensity_global
                    if negated:
                        target = _NEGATION_SWAP.get(emotion, 'Neutral')
                        scores[target] += add * 0.7
                    else:
                        scores[emotion] += add

    # ── Сарказм: переливаем долю позитива в негатив (Happy → Angry/Sad) ─────
    if is_sarcastic and scores['Happy'] > 0:
        flip = scores['Happy'] * 0.85
        scores['Happy'] -= flip
        # Если в тексте есть гневные/грустные сигналы — усиливаем доминанту,
        # иначе сливаем в Angry (типичный сарказм — раздражение).
        if scores['Sad'] > scores['Angry']:
            scores['Sad'] += flip * 0.7
        else:
            scores['Angry'] += flip * 0.7

    total = sum(scores.values())
    if total == 0:
        scores['Neutral'] = 1.0
        total = 1.0

    # Лёгкое усиление доминанты — чтобы не получать «всё по 14%»
    # Бустим топ-1, чтобы UI показывал явную эмоцию.
    arr = np.array([scores[e] for e in EMOTIONS], dtype='float64')
    arr = arr / arr.sum()
    arr = arr ** 1.35
    arr = arr / arr.sum()
    return {EMOTIONS[i]: float(arr[i] * 100.0) for i in range(len(EMOTIONS))}


def analyze_audio_emotion(audio_path: str) -> dict:
    """Анализ интонации: MFCC + RMS + ZCR + centroid + rolloff + pitch(F0) + voiced-ratio + speech-rate."""
    try:
        import librosa
        y, sr = librosa.load(audio_path, sr=22050, duration=12.0, mono=True)

        if len(y) < int(sr * 0.3):  # < 0.3с — слишком коротко
            return {e: (100.0 / len(EMOTIONS)) for e in EMOTIONS}

        # Обрезаем тишину по краям (top_db=30 — мягкий порог)
        y_trim, _ = librosa.effects.trim(y, top_db=30)
        if len(y_trim) >= int(sr * 0.2):
            y = y_trim

        # ── Глобальная энергия + детекция «почти-тишины» ─────────────────────
        energy_global = float(np.sqrt(np.mean(y ** 2)))
        if energy_global < 1e-4:
            # Полная тишина — уверенно нейтрально (а не «угадывать»)
            scores = {e: 5.0 for e in EMOTIONS}
            scores['Neutral'] = 70.0
            return scores

        # ── Энергия по кадрам: пиковость и дисперсия (взволнованная речь) ────
        rms_frames = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        energy = float(np.mean(rms_frames))
        energy_var = float(np.std(rms_frames) / (np.mean(rms_frames) + 1e-6))   # «дрожание» громкости
        energy_peak = float(np.percentile(rms_frames, 95))

        zcr      = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        rolloff  = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)))
        bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        contrast = float(np.mean(librosa.feature.spectral_contrast(y=y, sr=sr)))

        # ── Pitch (F0) через yin: критичен для эмоций ────────────────────────
        f0_mean = 0.0
        f0_std  = 0.0
        f0_range = 0.0
        try:
            f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr, frame_length=2048)
            f0_v = f0[np.isfinite(f0) & (f0 > 50) & (f0 < 500)]
            if len(f0_v) > 5:
                f0_mean  = float(np.median(f0_v))
                f0_std   = float(np.std(f0_v))
                f0_range = float(np.percentile(f0_v, 90) - np.percentile(f0_v, 10))
        except Exception:
            pass

        # ── Speech-rate: доля «озвученных» сегментов / длительность ──────────
        try:
            voiced = librosa.effects.split(y, top_db=25, frame_length=2048, hop_length=512)
            voiced_dur = float(sum((b - a) for a, b in voiced)) / sr
            voiced_ratio = voiced_dur / (len(y) / sr + 1e-6)
            n_voiced_segs = len(voiced)
            speech_rate = n_voiced_segs / max(0.5, len(y) / sr)  # сегментов в секунду
        except Exception:
            voiced_ratio = 0.5
            speech_rate = 2.0

        # ── MFCC: 13 коэффициентов, mean + std ───────────────────────────────
        mfccs      = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean  = np.mean(mfccs, axis=1)
        mfcc_std   = np.std(mfccs, axis=1)

        # ── Нормировка признаков к [0, 1] ────────────────────────────────────
        energy_n     = float(np.clip(energy / 0.07, 0, 1))
        energy_var_n = float(np.clip(energy_var / 1.2, 0, 1))
        peak_n       = float(np.clip(energy_peak / 0.15, 0, 1))
        zcr_n        = float(np.clip(zcr / 0.12, 0, 1))
        centroid_n   = float(np.clip(centroid / 4500.0, 0, 1))
        rolloff_n    = float(np.clip(rolloff / 7500.0, 0, 1))
        bandwidth_n  = float(np.clip(bandwidth / 3000.0, 0, 1))
        contrast_n   = float(np.clip(contrast / 25.0, 0, 1))
        rate_n       = float(np.clip(speech_rate / 4.0, 0, 1))         # быстрая речь
        voiced_n     = float(np.clip(voiced_ratio / 0.85, 0, 1))       # «говорят непрерывно»

        # Pitch-нормировка (среднее F0: 70–300 Гц)
        pitch_n      = float(np.clip((f0_mean - 80) / 200, 0, 1))      # высокий голос → счастье/удивление
        pitch_var_n  = float(np.clip(f0_std / 50, 0, 1))               # дрожание питча → страх
        pitch_rng_n  = float(np.clip(f0_range / 150, 0, 1))            # широкий диапазон → выразительность

        mfcc2_n  = float(np.clip((mfcc_mean[1] + 100) / 200, 0, 1))
        instab   = float(np.clip(np.mean(mfcc_std[1:6]) / 40, 0, 1))   # форманты «прыгают» → стресс

        # ── Эвристические правила (опираемся на психоакустику) ───────────────
        # Angry : высокая энергия + ниже центроид (грубый/«грудной» голос) +
        #         быстрая речь + умеренный, но напряжённый pitch
        s_angry    = (energy_n*0.30 + peak_n*0.15 + rate_n*0.20 +
                      (1-centroid_n)*0.15 + zcr_n*0.10 + pitch_rng_n*0.10)

        # Happy  : высокий pitch + большой pitch-range (мелодичность) +
        #         высокая энергия + быстрая речь + светлый тембр (centroid↑)
        s_happy    = (pitch_n*0.25 + pitch_rng_n*0.20 + energy_n*0.20 +
                      rate_n*0.15 + centroid_n*0.15 + mfcc2_n*0.05)

        # Sad    : низкая энергия + низкий pitch + малый range + медленно +
        #         мало голосовых сегментов (вздохи)
        s_sad      = ((1-energy_n)*0.25 + (1-pitch_n)*0.20 + (1-pitch_rng_n)*0.20 +
                      (1-rate_n)*0.20 + (1-voiced_n)*0.10 + (1-zcr_n)*0.05)

        # Fear   : сильная нестабильность pitch + высокий ZCR + рывки громкости +
        #         нестабильные форманты
        s_fear     = (pitch_var_n*0.30 + instab*0.20 + energy_var_n*0.20 +
                      zcr_n*0.15 + (1-energy_n)*0.10 + centroid_n*0.05)

        # Surprise: высокий pitch + резкий пик энергии + большой rolloff/range
        s_surprise = (peak_n*0.25 + pitch_n*0.20 + rolloff_n*0.20 +
                      pitch_rng_n*0.15 + energy_var_n*0.10 + contrast_n*0.10)

        # Disgust : низкий centroid + низкий pitch + умеренная энергия +
        #         медленная речь + узкий диапазон
        s_disgust  = ((1-centroid_n)*0.25 + (1-pitch_n)*0.20 + energy_n*0.15 +
                      (1-rate_n)*0.15 + (1-pitch_rng_n)*0.15 + (1-rolloff_n)*0.10)

        # Neutral : «спокойная» речь — питч в середине, энергия в середине, мало дрожаний
        neutral_distance = (abs(pitch_n - 0.4) + abs(energy_n - 0.4) +
                            pitch_var_n + energy_var_n + instab) / 5
        s_neutral  = float(np.clip(1.0 - neutral_distance, 0, 1)) * 0.6

        raw = {
            'Angry': s_angry, 'Happy': s_happy, 'Sad': s_sad,
            'Fear': s_fear, 'Surprise': s_surprise, 'Disgust': s_disgust,
            'Neutral': s_neutral,
        }
        # Подавляем отрицательные значения (из-за плавающей точки)
        raw = {k: max(0.0, v) for k, v in raw.items()}

        # Softmax-подобное усиление топа, чтобы доминанта была видна (без чрезмерной плоскости)
        vals = np.array(list(raw.values()), dtype='float64')
        vals = vals - vals.max()
        vals = np.exp(vals * 4.5)  # температура ~ 4.5
        vals = vals / vals.sum()
        raw = {k: float(vals[i] * 100.0) for i, k in enumerate(raw.keys())}
        return raw

    except Exception as ex:
        print(f"  ⚠️  audio error: {ex}")
        return {e: (100.0 / len(EMOTIONS)) for e in EMOTIONS}


# ── Загрузка моделей ──────────────────────────────────────────────────────────
model            = None
lie_model        = None
face_cascade     = None
model_loaded     = False
lie_model_loaded = False
_models_loading  = False
_models_load_started = False
_load_lock       = threading.Lock()
_load_progress   = {'stage': 'idle', 'detail': '', 'percent': 0}

# Глобальный замок для последовательного использования tf.predict (Keras не thread-safe)
_predict_lock    = threading.Lock()

# DNN face detector (OpenCV — точнее Haar; грузим лениво при первом использовании)
_dnn_face        = None
_dnn_tried       = False
_dnn_lock        = threading.Lock()

# Temporal smoothing для webcam: per-session кольцевой буфер (session_id → deque)
_frame_history_by_session: dict[str, deque] = {}
_history_lock    = threading.Lock()
_HISTORY_LEN     = 6   # ~1.5 сек при 4 FPS


def _download_from_hf(repo_id: str, filename: str) -> str | None:
    """Скачивает файл с HuggingFace Hub с прогрессом и проверкой локального fallback."""
    dest = os.path.join(MODELS_DIR, filename)
    # Если уже есть локально — сразу возвращаем
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return dest
    # Локальный fallback: ../models/filename (если запускали локально без HF)
    local_fallback = os.path.join(os.path.dirname(BASE_DIR), 'models', filename)
    if os.path.exists(local_fallback) and os.path.getsize(local_fallback) > 1024:
        try:
            import shutil
            shutil.copy(local_fallback, dest)
            print(f"  ✅ {filename} скопирован из локальной папки models/")
            return dest
        except Exception as e:
            print(f"  ⚠️  не удалось скопировать локальный {filename}: {e}")
    try:
        import requests
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
        headers = {}
        if token:
            headers['Authorization'] = f'Bearer {token}'
        print(f"  📥 Скачиваю {filename} с {url}...")
        r = requests.get(url, headers=headers, stream=True, timeout=300)
        r.raise_for_status()
        total = int(r.headers.get('Content-Length', 0))
        downloaded = 0
        with open(dest, 'wb') as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        _load_progress['detail'] = f"{filename}: {pct}%"
                        _load_progress['percent'] = pct
        size_mb = os.path.getsize(dest) / 1024 / 1024
        print(f"  ✅ {filename} готов ({size_mb:.1f} MB)")
        return dest
    except Exception as e:
        print(f"  ❌ Ошибка скачивания {filename}: {e}")
        if os.path.exists(dest):
            try:
                os.remove(dest)  # удаляем неполный файл
            except OSError:
                pass
        return None


def _load_cascade():
    """Загружает Haar cascade (быстро, при старте)."""
    global face_cascade
    try:
        import cv2
        cascade_path = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')
        if os.path.exists(cascade_path):
            face_cascade = cv2.CascadeClassifier(cascade_path)
            print("✅ Face cascade готов")
    except Exception as e:
        print(f"⚠️  Ошибка загрузки cascade: {e}")


def load_models():
    """Скачивает и загружает ML-модели. Безопасно вызывается из любого потока."""
    global model, lie_model, model_loaded, lie_model_loaded, _models_loading, face_cascade

    with _load_lock:
        if model_loaded or _models_loading:
            return
        _models_loading = True
    _load_progress['stage'] = 'downloading'

    HF_REPO = os.environ.get('HF_REPO_ID', 'Makaryi/emotion-models').strip()
    print(f"\n{'='*55}")
    print(f"🔄 Загрузка моделей из {HF_REPO}")
    print(f"{'='*55}")

    # ── Скачиваем с HuggingFace ───────────────────────────────────────────────
    _download_from_hf(HF_REPO, 'best_emotion_model.h5')
    _download_from_hf(HF_REPO, 'lie_detector_model.h5')
    _load_progress['stage'] = 'loading'
    _load_progress['detail'] = 'инициализация TensorFlow…'

    # ── Патч для совместимости версий Keras ──────────────────────────────────
    try:
        import tensorflow as tf
        _orig_input_init = tf.keras.layers.InputLayer.__init__
        def _patched_input_init(self, *args, **kwargs):
            kwargs.pop('optional', None)
            # Если уже есть input_shape/shape — конфликтующий batch_shape лучше убрать
            if 'input_shape' in kwargs or 'shape' in kwargs:
                kwargs.pop('batch_shape', None)
            _orig_input_init(self, *args, **kwargs)
        tf.keras.layers.InputLayer.__init__ = _patched_input_init
    except Exception:
        pass

    def _safe_load(path):
        import tensorflow as tf
        # Попытка 1: стандартная загрузка
        try:
            return tf.keras.models.load_model(path, compile=False)
        except Exception:
            pass
        # Попытка 2: через custom_object_scope с патчем InputLayer
        try:
            class _CompatInputLayer(tf.keras.layers.InputLayer):
                def __init__(self, *args, **kwargs):
                    kwargs.pop('optional', None)
                    super().__init__(*args, **kwargs)
            with tf.keras.utils.custom_object_scope({'InputLayer': _CompatInputLayer}):
                return tf.keras.models.load_model(path, compile=False)
        except Exception:
            pass
        # Попытка 3: только веса + пересборка архитектуры вручную
        try:
            import h5py
            with h5py.File(path, 'r') as f:
                model_config = f.attrs.get('model_config', None)
            if model_config:
                import json
                cfg = json.loads(model_config)
                # Убираем 'optional' рекурсивно
                cfg_str = json.dumps(cfg).replace(', "optional": false', '').replace(', "optional": true', '')
                m = tf.keras.models.model_from_json(cfg_str)
                m.load_weights(path)
                return m
        except Exception as e3:
            print(f"  ❌ Все попытки загрузки провалились: {e3}")
        return None

    # ── Emotion model ─────────────────────────────────────────────────────────
    path = os.path.join(MODELS_DIR, 'best_emotion_model.h5')
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        _load_progress['detail'] = 'эмоции — загрузка весов'
        m = _safe_load(path)
        if m is not None:
            # Прогрев — первый predict долго инициализируется
            try:
                m.predict(np.zeros((1, 48, 48, 1), dtype='float32'), verbose=0)
            except Exception:
                pass
            model = m
            model_loaded = True
            print(f"✅ Emotion model загружен ({os.path.getsize(path)//1024//1024} MB)")
        else:
            print("⚠️  Emotion model не удалось загрузить")
    else:
        print("⚠️  best_emotion_model.h5 не найден")

    # ── Lie detector model ────────────────────────────────────────────────────
    path = os.path.join(MODELS_DIR, 'lie_detector_model.h5')
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        _load_progress['detail'] = 'детектор лжи — загрузка весов'
        m = _safe_load(path)
        if m is not None:
            try:
                m.predict({'video_input': np.zeros((1, 48, 48, 1), dtype='float32'),
                           'audio_input': np.zeros((1, 40), dtype='float32')}, verbose=0)
            except Exception:
                pass
            lie_model = m
            lie_model_loaded = True
            print("✅ Lie model загружен")
        else:
            print("⚠️  Lie model не удалось загрузить")
    else:
        print("⚠️  lie_detector_model.h5 не найден")

    print(f"{'='*55}\n")

    # ── Haar cascade ──────────────────────────────────────────────────────────
    try:
        import cv2
        cascade_path = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')
        if os.path.exists(cascade_path) and face_cascade is None:
            face_cascade = cv2.CascadeClassifier(cascade_path)
            print("✅ Face cascade готов")
    except Exception as e:
        print(f"⚠️  Ошибка загрузки cascade: {e}")

    _load_progress['stage'] = 'ready' if (model_loaded or lie_model_loaded) else 'failed'
    _load_progress['percent'] = 100
    _load_progress['detail'] = 'готово'
    _models_loading = False  # сброс — повторный вызов теперь корректно проверит model_loaded


print("=" * 55)
print("🚀  AI Emotion & Lie Detector  —  Production v5.2")
print("=" * 55)
# Cascade грузим при старте (маленький файл ~1MB)
_load_cascade()


def _start_background_load():
    """Запускает загрузку моделей в фоне, чтобы первый запрос не висел."""
    global _models_load_started
    with _load_lock:
        if _models_load_started:
            return
        _models_load_started = True
    t = threading.Thread(target=load_models, daemon=True, name='model-loader')
    t.start()
    print("⏳  ML-модели грузятся в фоне (status: /api/status)")


# Стартуем загрузку немедленно (gunicorn --preload подтянет это в воркерах)
_start_background_load()
print("=" * 55)


def allowed_file(fname):
    return '.' in fname and fname.rsplit('.', 1)[1].lower() in ALLOWED_EXT


def _ensure_models():
    """Если модели ещё не запущены — поднимаем фоновую загрузку (не блокируя)."""
    if not model_loaded:
        _start_background_load()


def _normalize(scores: dict) -> dict:
    total = sum(scores.values())
    if total <= 0:
        return scores
    return {k: (v / total) * 100 for k, v in scores.items()}


def _preprocess_roi(roi_gray):
    """Preprocessing matching FER-2013 training: rescale=1./255, grayscale 48x48."""
    return (roi_gray.astype('float32') / 255.0)[np.newaxis, :, :, np.newaxis]


def _get_dnn_detector():
    """Лениво загружает OpenCV DNN face detector (ResNet-SSD) — точнее Haar.
    Веса берутся из стандартной поставки opencv, либо качаются с GitHub."""
    global _dnn_face, _dnn_tried
    if _dnn_face is not None or _dnn_tried:
        return _dnn_face
    with _dnn_lock:
        if _dnn_face is not None or _dnn_tried:
            return _dnn_face
        _dnn_tried = True
        try:
            import cv2
            proto_path = os.path.join(MODELS_DIR, 'deploy.prototxt')
            model_path = os.path.join(MODELS_DIR, 'res10_300x300_ssd_iter_140000.caffemodel')
            # Скачиваем при отсутствии
            if not (os.path.exists(proto_path) and os.path.exists(model_path)):
                import requests
                urls = {
                    proto_path: 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt',
                    model_path: 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel',
                }
                for dst, url in urls.items():
                    if os.path.exists(dst):
                        continue
                    try:
                        print(f"  📥 DNN face: {os.path.basename(dst)}…")
                        r = requests.get(url, timeout=60, stream=True)
                        r.raise_for_status()
                        with open(dst, 'wb') as f:
                            for chunk in r.iter_content(65536):
                                f.write(chunk)
                    except Exception as e:
                        print(f"  ⚠️  DNN face download failed: {e}")
                        return None
            if os.path.exists(proto_path) and os.path.exists(model_path):
                _dnn_face = cv2.dnn.readNetFromCaffe(proto_path, model_path)
                print("✅ DNN face detector готов")
        except Exception as e:
            print(f"⚠️  DNN init: {e}")
    return _dnn_face


def _detect_faces(img_bgr_or_rgb, gray, is_rgb=True, conf_threshold=0.45):
    """Возвращает список (x, y, w, h). Сначала пытается DNN, потом Haar."""
    import cv2
    ih, iw = gray.shape

    # 1) DNN (если доступен) — точнее на разных углах/освещении
    net = _get_dnn_detector()
    if net is not None:
        try:
            img = img_bgr_or_rgb
            if is_rgb:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0,
                                         (300, 300), (104.0, 177.0, 123.0))
            net.setInput(blob)
            det = net.forward()
            boxes = []
            for i in range(det.shape[2]):
                conf = float(det[0, 0, i, 2])
                if conf < conf_threshold:
                    continue
                box = det[0, 0, i, 3:7] * np.array([iw, ih, iw, ih])
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(iw - 1, x2), min(ih - 1, y2)
                if x2 - x1 > 25 and y2 - y1 > 25:
                    boxes.append((x1, y1, x2 - x1, y2 - y1))
            if boxes:
                return boxes
        except Exception as e:
            print(f"  ⚠️  DNN detect fallback: {e}")

    # 2) Haar fallback
    if face_cascade is not None:
        gray_eq = cv2.equalizeHist(gray)
        detected = face_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
        return [tuple(int(v) for v in d) for d in detected]
    return []


def _crop_face_roi(gray, x, y, w, h, pad_ratio=0.18):
    """Расширяет бокс с паддингом и режет до 48×48 для модели."""
    import cv2
    ih, iw = gray.shape
    pad = int(max(w, h) * pad_ratio)
    x1 = max(0, x - pad); y1 = max(0, y - pad)
    x2 = min(iw, x + w + pad); y2 = min(ih, y + h + pad)
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)


def _smooth_history(session_id: str, scores: dict) -> dict:
    """Экспоненциально взвешенное среднее (новее — важнее)."""
    with _history_lock:
        hist = _frame_history_by_session.setdefault(session_id, deque(maxlen=_HISTORY_LEN))
        hist.append(scores)
        if len(hist) == 1:
            return dict(scores)
        weights = np.array([0.6 ** (len(hist) - 1 - i) for i in range(len(hist))])
        weights = weights / weights.sum()
        out = {}
        for e in EMOTIONS:
            out[e] = float(sum(weights[i] * hist[i].get(e, 0.0) for i in range(len(hist))))
    return _normalize(out)


def _reset_history(session_id: str):
    with _history_lock:
        _frame_history_by_session.pop(session_id, None)


def _predict_face_emotion(img_array) -> dict | None:
    """Возвращает dict эмоций по numpy RGB-изображению, или None если нет лица/модели."""
    import cv2
    if not model_loaded:
        return None

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    faces = _detect_faces(img_array, gray, is_rgb=True)
    if not faces:
        return None

    # Берём самое большое лицо
    (x, y, w, h) = max(faces, key=lambda r: r[2] * r[3])
    roi = _crop_face_roi(gray, x, y, w, h)
    if roi is None:
        return None
    roi = _preprocess_roi(roi)
    with _predict_lock:
        pred = model.predict(roi, verbose=0)
    scores = {EMOTIONS[i]: float(pred[0][i] * 100) for i in range(len(EMOTIONS))}
    return _normalize(scores)


# ── Страницы ──────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/camera')
def camera():
    return render_template('camera.html')

@app.route('/photo')
def photo():
    return render_template('photo.html')

@app.route('/text')
def text_page():
    return render_template('text.html')

@app.route('/audio')
def audio():
    return render_template('audio.html')

@app.route('/lie-detector')
def lie_detector():
    return render_template('lie_detector.html')


# ── API ───────────────────────────────────────────────────────────────────────
@app.route('/api/status')
def api_status():
    return jsonify({
        'status': 'ok',
        'model_loaded': model_loaded,
        'lie_model_loaded': lie_model_loaded,
        'face_detector': face_cascade is not None,
        'loading': _models_loading,
        'load_progress': _load_progress,
        'emotions': EMOTIONS,
        'version': '5.2'
    })


@app.route('/api/recognize-text', methods=['POST'])
def recognize_text():
    try:
        _ensure_models()
        data = request.get_json(silent=True) or {}
        text = data.get('text', '').strip()
        if not text:
            return jsonify({'error': 'No text provided'}), 400

        scores = analyze_text_emotion(text)
        best = max(scores, key=scores.get)
        return jsonify({
            'status': 'success',
            'emotion': best,
            'emoji': EMOTION_EMOJI[best],
            'confidence': scores[best],
            'scores': scores,
            'text_length': len(text)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recognize-face', methods=['POST'])
def recognize_face():
    try:
        _ensure_models()
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        file = request.files['image']
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        from PIL import Image
        import cv2

        img = Image.open(file.stream)
        img_array = np.array(img.convert('RGB'))

        if not model_loaded:
            return jsonify({
                'error': 'Модель ещё загружается, попробуйте через несколько секунд',
                'loading': True,
                'load_progress': _load_progress,
            }), 503

        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        ih, iw = gray.shape
        faces = _detect_faces(img_array, gray, is_rgb=True)
        if not faces and face_cascade is None and _get_dnn_detector() is None:
            return jsonify({'error': 'Face detector not available'}), 503
        n_faces = len(faces)
        faces_result = []
        for i, (x, y, w, h) in enumerate(faces):
            roi = _crop_face_roi(gray, x, y, w, h)
            if roi is None:
                continue
            roi = _preprocess_roi(roi)
            with _predict_lock:
                pred = model.predict(roi, verbose=0)
            scores = {EMOTIONS[j]: float(pred[0][j] * 100) for j in range(len(EMOTIONS))}
            scores = _normalize(scores)
            best = max(scores, key=scores.get)
            # Если уверенность ниже 28% — модель «не уверена», помечаем как Neutral
            if scores[best] < 28.0 and best != 'Neutral':
                best = 'Neutral'
            faces_result.append({
                'face_id': i + 1,
                'emotion': best,
                'emoji': EMOTION_EMOJI[best],
                'confidence': scores[best],
                'scores': scores,
                'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
            })

        return jsonify({
            'status': 'success',
            'num_faces': n_faces,
            'faces': faces_result,
            'image_size': {'width': int(iw), 'height': int(ih)},
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recognize-audio', methods=['POST'])
def recognize_audio():
    try:
        _ensure_models()
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio provided'}), 400

        file = request.files['audio']
        fname = secure_filename(file.filename or 'audio.wav')
        audio_path = os.path.join(UPLOADS_DIR, fname)
        file.save(audio_path)

        try:
            scores = analyze_audio_emotion(audio_path)
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)

        best = max(scores, key=scores.get)
        return jsonify({
            'status': 'success',
            'emotion': best,
            'emoji': EMOTION_EMOJI[best],
            'confidence': scores[best],
            'scores': scores
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recognize-frame', methods=['POST'])
def recognize_frame():
    try:
        _ensure_models()
        import cv2
        data = request.get_json(silent=True) or {}
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        # session_id — стабилен в пределах сессии браузера, чтобы сглаживание не текло между пользователями
        session_id = data.get('session_id') or request.remote_addr or 'default'
        reset = bool(data.get('reset'))
        if reset:
            _reset_history(session_id)

        img_bytes = base64.b64decode(data['image'].split(',')[-1])
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))
        img_array = np.array(img.convert('RGB'))

        empty = {
            'status': 'success', 'face_detected': False,
            'emotion': 'None', 'emoji': '-', 'confidence': 0,
            'scores': {e: 0 for e in EMOTIONS},
            'model_loaded': model_loaded, 'loading': _models_loading,
            'load_progress': _load_progress,
        }

        if face_cascade is None and _get_dnn_detector() is None:
            return jsonify(empty)

        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        ih, iw = gray.shape
        faces = _detect_faces(img_array, gray, is_rgb=True)

        if not faces:
            _reset_history(session_id)  # нет лица — сброс
            return jsonify(empty)

        (x, y, w, h) = max(faces, key=lambda r: r[2] * r[3])
        scores = {e: 0.0 for e in EMOTIONS}

        if model_loaded:
            roi = _crop_face_roi(gray, x, y, w, h)
            if roi is None:
                return jsonify(empty)
            roi_in = _preprocess_roi(roi)
            with _predict_lock:
                pred = model.predict(roi_in, verbose=0)
            scores = {EMOTIONS[i]: float(pred[0][i] * 100) for i in range(len(EMOTIONS))}
            scores = _normalize(scores)

            # Temporal smoothing с экспоненциальным весом (новее — важнее)
            scores = _smooth_history(session_id, scores)
        else:
            scores['Neutral'] = 100.0

        best = max(scores, key=scores.get)
        # Confidence floor — при низкой уверенности не «угадываем» эмоцию
        if scores[best] < 32.0 and best != 'Neutral':
            best = 'Neutral'
        return jsonify({
            'status': 'success',
            'face_detected': True,
            'emotion': best,
            'emoji': EMOTION_EMOJI[best],
            'confidence': scores[best],
            'scores': scores,
            'box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
            'image_size': {'width': int(iw), 'height': int(ih)},
            'model_loaded': model_loaded,
            'loading': _models_loading,
            'load_progress': _load_progress,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# история детектора лжи — по сессиям
_lie_history_by_session: dict[str, deque] = {}
_lie_history_lock = threading.Lock()


@app.route('/api/detect-lie', methods=['POST'])
def detect_lie():
    try:
        _ensure_models()
        import cv2
        data = request.get_json(silent=True) or {}
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        session_id = data.get('session_id') or request.remote_addr or 'default'
        with _lie_history_lock:
            if data.get('reset'):
                _lie_history_by_session.pop(session_id, None)
            hist = _lie_history_by_session.setdefault(session_id, deque(maxlen=8))

        img_bytes = base64.b64decode(data['image'].split(',')[-1])
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))
        img_array = np.array(img.convert('RGB'))

        audio_features = np.array(data.get('audio_features', [0] * 40), dtype='float32')
        audio_features = np.resize(audio_features, (40,))

        lie_prob    = 0.0
        face_stress = 0.0
        face_detected = False
        # Аудио-стресс: средняя энергия + дисперсия (нестабильность дрожащего голоса)
        audio_energy = float(np.clip(np.mean(np.abs(audio_features)) * 100 * 1.5, 0, 100))
        audio_var    = float(np.clip(np.std(audio_features) * 100 * 2.0, 0, 100))
        audio_stress = float(np.clip(audio_energy * 0.6 + audio_var * 0.4, 0, 100))

        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        faces = _detect_faces(img_array, gray, is_rgb=True)
        face_detected = len(faces) > 0

        if face_detected:
            (x, y, w, h) = max(faces, key=lambda r: r[2] * r[3])
            roi_gray = _crop_face_roi(gray, x, y, w, h)
            if roi_gray is not None:
                roi = _preprocess_roi(roi_gray)
                if lie_model_loaded:
                    audio_in = audio_features[np.newaxis, :]
                    with _predict_lock:
                        pred = lie_model.predict(
                            {'video_input': roi, 'audio_input': audio_in}, verbose=0)
                    lie_prob    = float(np.clip(pred[0][0] * 100, 0, 100))
                    face_stress = float(np.clip(lie_prob * 0.8, 0, 100))
                elif model_loaded:
                    # Нет lie модели, но есть emotion — оцениваем стресс по эмоции
                    with _predict_lock:
                        pred = model.predict(roi, verbose=0)
                    scores = {EMOTIONS[i]: float(pred[0][i]) for i in range(len(EMOTIONS))}
                    stress = scores.get('Angry', 0) + scores.get('Fear', 0) + \
                             scores.get('Disgust', 0) + scores.get('Sad', 0) * 0.5
                    face_stress = float(np.clip(stress * 100, 0, 100))
                    lie_prob    = float(np.clip(face_stress * 0.6 + audio_stress * 0.4, 0, 100))

        # Сглаживание lie_prob по последним 8 кадрам
        hist.append(lie_prob)
        smoothed = sum(hist) / len(hist)

        return jsonify({
            'status': 'success',
            'face_detected': face_detected,
            'lie_probability': float(np.clip(smoothed, 0, 100)),
            'face_stress': float(np.clip(face_stress, 0, 100)),
            'audio_stress': float(np.clip(audio_stress, 0, 100)),
            'model_loaded': model_loaded,
            'lie_model_loaded': lie_model_loaded,
            'loading': _models_loading,
            'load_progress': _load_progress,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recognize-combined', methods=['POST'])
def recognize_combined():
    try:
        _ensure_models()
        import cv2
        results = {}

        # Текст
        text = request.form.get('text', '').strip()
        if text:
            scores = analyze_text_emotion(text)
            best = max(scores, key=scores.get)
            results['text'] = {'emotion': best, 'emoji': EMOTION_EMOJI[best],
                                'confidence': scores[best], 'scores': scores}

        # Изображение / фото
        if 'image' in request.files and request.files['image'].filename:
            from PIL import Image
            img = Image.open(request.files['image'].stream)
            img_array = np.array(img.convert('RGB'))
            face_scores = _predict_face_emotion(img_array)
            if face_scores:
                best = max(face_scores, key=face_scores.get)
                results['face'] = {'emotion': best, 'emoji': EMOTION_EMOJI[best],
                                   'confidence': face_scores[best], 'scores': face_scores}
            else:
                results['face'] = {'emotion': 'Neutral', 'emoji': '😐',
                                   'confidence': 100.0, 'scores': {},
                                   'note': 'Face not detected or model not loaded'}

        # Аудио
        if 'audio' in request.files and request.files['audio'].filename:
            file = request.files['audio']
            fname = secure_filename(file.filename or 'audio.wav')
            audio_path = os.path.join(UPLOADS_DIR, fname)
            file.save(audio_path)
            try:
                scores = analyze_audio_emotion(audio_path)
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
            best = max(scores, key=scores.get)
            results['audio'] = {'emotion': best, 'emoji': EMOTION_EMOJI[best],
                                 'confidence': scores[best], 'scores': scores}

        return jsonify({'status': 'success', 'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Error handlers ─────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8888))
    app.run(debug=False, host='0.0.0.0', port=port)
