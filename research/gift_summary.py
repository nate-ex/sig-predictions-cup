import pandas as pd, numpy as np
b=pd.read_pickle("data/research/gift/sweeps.pkl")
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_colwidth",38)
b["day"]=b.t.dt.strftime("%m-%d")
print(b.groupby("day").agg(n=("ex","size"),n6=("sh_6",lambda s:(s>0).sum()),gift6=("gift_6","sum"),gift10=("gift_10","sum"),tape6=("tape_gift6","sum"),ideal=("ideal_gift","sum"),got=("got_shares","sum"),gotgift=("got_gift","sum"),ladder=("ladder_on","mean")).round(0))
print(b.groupby("catch_side").agg(n6=("sh_6",lambda s:(s>0).sum()),ideal=("ideal_gift","sum"),tape6=("tape_gift6","sum"),got=("got_gift","sum")))
big=b.sort_values("ideal_gift",ascending=False).head(40)
print(big[["t","ex","title","catch_side","shares","fair","conf","mid","reach_p","through_fair","past_mid","ideal_gift","ideal_p","tape_gift6","our_n","our_best","our_shares","got_shares","got_gift","ladder_on","mid_1h","mid_6h"]].to_string())
