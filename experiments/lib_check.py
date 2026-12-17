import sys, json; sys.path.insert(0, sys.argv[2])
from common import *
import keras
D = sys.argv[1]; side = keras.models.load_model(sys.argv[3], compile=False, safe_mode=False); TH = json.load(open(sys.argv[3]+".thresholds.json")); emb = load_encoder(D); SPL = re.compile(r"(?<=[.!?…])\s+"); T = 80
def run(own, opp):
    o, om, q, al, sm = np.zeros((1, T, 512), np.float32), np.zeros((1, T), np.float32), np.zeros((1, T, 512), np.float32), np.zeros((1, T, T), np.float32), np.zeros((1, T, 1), np.float32)
    s1 = [(k, s) for k, t in own for s in SPL.split(t)]; s2 = [(k, s) for k, t in opp for s in SPL.split(t)]; E1 = emb([s for _, s in s1]); n = len(s1); o[0, :n] = E1; om[0, :n] = 1
    if s2:
        E2 = emb([s for _, s in s2]); m = len(s2); q[0, :m] = E2; al[0, :n, :m] = (np.array([k for k, _ in s2])[None] < np.array([k for k, _ in s1])[:, None]); sm[0, :n, 0] = np.where(al[0, :n, :m] > 0, E1 @ E2.T, 0).max(1)
    return np.round(side.predict([o, om, q, al, sm], verbose=0)[0][0], 2)
A = [(1, "Предлагаю открыть библиотеку по субботам на пробный месяц. Тогда ею смогут пользоваться те, кто работает по будням."), (3, "По нашему расчёту, для покрытия расходов нужно 20 посещений за субботу. На каждую из четырёх суббот записались по 30 человек. Через месяц сравним записи с фактической посещаемостью.")]
B = [(2, "Предлагаю сохранить нынешний график. Если читателей по субботам окажется мало, смена не окупится."), (4, "Запись ещё не гарантирует визит. Поэтому я бы сохранил нынешний график.")]
print("thresholds", {k: [round(x,2) for x in v] for k,v in TH.items()})
for n, own, opp in (("A", A, B), ("B", B, A)):
    print(n, "whole side", run(own, opp)); [print("   utterance", k, run([(k, t)], [x for x in opp if x[0] < k])) for k, t in own]; [print("      sentence", run([(k, s)], []), s) for k, t in own for s in SPL.split(t)]
for s in ["Я считаю, что библиотеку нужно открыть по субботам.", "Библиотеку следует открыть по субботам.", "Предлагаю открыть библиотеку по субботам.", "Я против открытия библиотеки по субботам.", "Наша позиция: график надо сохранить.", "Мы за отмену школьной формы.", "Например, в Бишкеке после такого эксперимента посещаемость выросла на 40 процентов."]: print("  ", run([(1, s)], []), s)
