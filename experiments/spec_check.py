import sys; sys.path.insert(0, sys.argv[2])
from common import *
M = re.compile(r"(?<!\w)(потому что|так как|поскольку|ведь|если|тогда|поэтому|значит|следовательно|например|иначе)(?!\w)", re.I)
S = {
 "library": [(1, "А", "Предлагаю открыть библиотеку по субботам на пробный месяц. Тогда ею смогут пользоваться те, кто работает по будням."), (2, "Б", "Предлагаю сохранить нынешний график. Если читателей по субботам окажется мало, смена не окупится."), (3, "А", "По нашему расчёту, для покрытия расходов нужно 20 посещений за субботу. На каждую из четырёх суббот записались по 30 человек. Через месяц сравним записи с фактической посещаемостью."), (4, "Б", "Запись ещё не гарантирует визит. Поэтому я бы сохранил нынешний график.")],
 "bare theses": [(1, "А", "Школьную форму нужно отменить."), (2, "Б", "Школьную форму нужно сохранить.")],
 "greeting only": [(2, "А", "Форму нужно отменить: она дорогая, а дети вырастают из неё за год."), (3, "Б", "Добрый вечер, уважаемые зрители!")]}
emb = load_encoder(sys.argv[1]); sp = re.compile(r"(?<=[.!?…])\s+")
for n, us in S.items():
    first = {k: min([i for i, l, t in us if l == k and M.search(t)], default=None) for k in "АБ"}
    can = {k: first["Б" if k == "А" else "А"] is not None and any(i > first["Б" if k == "А" else "А"] for i, l, _ in us if l == k) for k in "АБ"}
    c = {k: emb([s for _, l, t in us if l == k for s in sp.split(t)]) for k in "АБ"}; c = {k: (lambda v: v/np.linalg.norm(v))((e/np.linalg.norm(e, axis=1, keepdims=True)).mean(0)) for k, e in c.items()}
    print(f"{n:14s} first argument by marker words {first} | reply criterion applies: {all(can.values())} | subject cosine {float(c['А'] @ c['Б']):.2f}")
print("медведь matched:", bool(M.search("медведь")), "| ведь matched:", bool(M.search("Ведь это дорого")))
