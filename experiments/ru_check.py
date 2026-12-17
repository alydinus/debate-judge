import sys; sys.path.insert(0, sys.argv[2])
from common import *
import keras
D = sys.argv[1]; emb = load_encoder(D); pa = keras.models.load_model(f"{D}/pos_arg.keras"); ql = keras.models.load_model(f"{D}/quality.keras"); rl = keras.models.load_model(f"{D}/relation.keras")
sides = [keras.models.load_model(f"{D}/ddo/side_rnn{k}.keras", safe_mode=False) for k in (0, 1)]
S = re.compile(r"(?<=[.!?…])\s+")
A = ["Предлагаю открыть библиотеку по субботам на пробный месяц. Тогда ею смогут пользоваться те, кто работает по будням.", "По нашему расчёту, для покрытия расходов нужно 20 посещений за субботу. На каждую из четырёх суббот записались по 30 человек. Через месяц сравним записи с фактической посещаемостью."]
B = ["Предлагаю сохранить нынешний график. Если читателей по субботам окажется мало, смена не окупится.", "Запись ещё не гарантирует визит. Поэтому я бы сохранил нынешний график."]
other = ["Добрый вечер, уважаемые зрители!", "Спасибо, что пришли.", "Школьную форму нужно отменить.", "Школьную форму нужно сохранить.", "Форму нужно отменить: она дорогая, а дети вырастают из неё за год.", "Мы победили в этих дебатах.", "Вчера я ходил в кино."]
def show(name, ss):
    e = emb(ss); p = pa.predict(e, verbose=0); q = ql.predict(e, verbose=0)[:, 0]
    print("--", name); [print(f"  pos {a:.2f} arg {b:.2f} qual {c:.2f} | {s}") for (a, b), c, s in zip(p, q, ss)]; return e
a = [s for t in A for s in S.split(t)]; b = [s for t in B for s in S.split(t)]; ea, eb = show("A", a), show("B", b); show("other", other)
for k, m in enumerate(sides): f = lambda e: float(m([e[None], np.ones((1, len(e)), np.float32)])[0, 0]); print(f"winner net rnn={k}: A {f(ea):.2f}  B {f(eb):.2f} -> {'A' if f(ea) > f(eb) else 'B'} p={1/(1+np.exp(f(eb)-f(ea))):.2f}")
print("relation reply->argument (entail/neutral/contra):")
for x, y in ((b[2], a[3]), (b[2], a[0]), (a[2], b[1]), (b[0], a[0]), (other[6], a[3])):
    u, v = emb([y]), emb([x]); r = rl.predict(np.concatenate([u, v, abs(u-v), u*v], 1), verbose=0)[0]; print("  ", np.round(r, 2), "|", x, "<-", y)
