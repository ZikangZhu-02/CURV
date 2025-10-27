# Table 1
# office-home 5%-budget
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA ft
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA mme
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA RAA
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA LAA

python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/LADA ADA.AL LAS ADA.DA mme OPTIM.SOURCE_LR 0.01 OPTIM.ADAPT_LR 0.01 OPTIM.BASE_LR_MULT 0.01

python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/LADA ADA.AL LAS ADA.DA mme OPTIM.SOURCE_LR 0.01 OPTIM.ADAPT_LR 0.01 OPTIM.BASE_LR_MULT 0.0

python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/LADA ADA.AL LAS ADA.DA mme OPTIM.SOURCE_LR 0.01

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR ADA.AL CUR ADA.DA mme

python main.py --cfg configs/officehome_without.yaml --gpu 0 --log log/oh/TQS ADA.AL TQS ADA.DA dann

python main.py --cfg configs/officehome.yaml --gpu 1 --log log/oh/MHP ADA.AL MHP ADA.DA mme

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_f ADA.AL CUR_f ADA.DA mme CUR.H 0.001

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_f ADA.AL CUR_f ADA.DA mme CUR.H 0.005

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_m ADA.AL CUR_m ADA.DA mme CUR.H 0.1

python main.py --cfg configs/officehome_without.yaml --gpu 1 --log log/oh/CUR_mrr ADA.AL CUR_mrr ADA.DA ft CUR.H 0.05 CUR.TYPE CUR LADA.S_PROP_ITER 2

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_me ADA.AL CUR_me ADA.DA mme CUR.H 0.1

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_me ADA.AL CUR_me ADA.DA mme CUR.H 0.1 CUR.TYPE BRIER

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_m ADA.AL CUR_m ADA.DA mme CUR.H 0.1 CUR.MAR 0.5

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_tf ADA.AL CUR_tf ADA.DA mme CUR.H 0.1

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_eb ADA.AL CUR_eb ADA.DA mme CUR.H 0.1 CUR.TYPE CUR

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_nb ADA.AL CUR_nb ADA.DA mme CUR.H 0.1 CUR.TYPE CUR

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_nnb ADA.AL CUR_nnb ADA.DA mme CUR.H 0.1 CUR.TYPE CUR

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_mle ADA.AL CUR_mle ADA.DA mme CUR.H 0.1 CUR.TYPE CUR

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/CUR_mlr ADA.AL CUR_mlr ADA.DA mme CUR.H 0.1 CUR.TYPE CUR

python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/GCS ADA.AL GCS ADA.DA mme

# office-home 10%-budget
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA RAA LADA.S_M 5 ADA.BUDGET 0.1
python main.py --cfg configs/officehome.yaml --gpu 0 --log log/oh/LADA ADA.AL LAS ADA.DA LAA LADA.S_M 5 ADA.BUDGET 0.1

# office-home rsut 10%-budget
python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/LADA ADA.AL LAS ADA.DA RAA LADA.S_M 5 ADA.BUDGET 0.1
python main.py --cfg configs/officehome_RSUT.yaml --gpu 0 --log log/oh_RSUT/LADA ADA.AL LAS ADA.DA LAA LADA.S_M 5 ADA.BUDGET 0.1

# office-31 5%-budget
python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/LADA ADA.AL LAS ADA.DA LAA

python main.py --cfg configs/office31.yaml --gpu 0 --log log/office31/CUR_t ADA.AL CUR_t ADA.DA mme

# visda 5%-budget
python main.py --cfg configs/visda.yaml --gpu 0 --log log/visda/LADA ADA.AL LAS ADA.DA LAA


