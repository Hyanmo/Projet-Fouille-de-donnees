#!/usr/bin/env python3
from pathlib import Path
import argparse
from olist_analysis.data import load_tables,prepare
from olist_analysis.svm_earlystop import run_comparison


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='SVM调参及CNN/GRU宽松早停对照')
    parser.add_argument('--raw-dir',type=Path,default=root/'data/raw')
    parser.add_argument('--output-dir',type=Path,default=root/'outputs/svm_earlystop')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    tables,_ = load_tables(args.raw_dir)
    orders,_,_ = prepare(tables)
    validation,test = run_comparison(orders,args.output_dir,root/'outputs/tuning',root/'outputs',args.resume)
    refresh_search_plot(args.output_dir)
    print('\nValidation:\n',validation.to_string(index=False))
    print('\nTest:\n',test[['model','variant','accuracy','macro_f1','selected']].to_string(index=False))
    print('Saved:',args.output_dir.resolve())



def refresh_search_plot(output):
    # Separate presentation from model training; also runs after completed --resume.
    import os,tempfile
    import pandas as pd
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'olist-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    trials = pd.read_csv(output/'svm_trials.csv')
    fig,axes = plt.subplots(1,2,figsize=(12,4))
    for i,(ax,weight) in enumerate(zip(axes,['none','balanced'])):
        table = trials.loc[trials['class_weight'].eq(weight)].pivot(index='representation',columns='C',values='macro_f1')
        im = ax.imshow(table.to_numpy(),vmin=0.5,vmax=0.75,cmap='viridis')
        ax.set_xticks(range(len(table.columns)),table.columns)
        ax.set_yticks(range(len(table.index)))
        ax.set_yticklabels(table.index if i==0 else ['']*len(table.index))
        for row in range(len(table)):
            for col in range(len(table.columns)):
                value = table.iloc[row,col]
                ax.text(col,row,f'{value:.3f}',ha='center',va='center',
                        color='black' if value>0.67 else 'white')
        ax.set_title(f'SVM validation Macro F1: weight={weight}',fontsize=11)
        ax.set_xlabel('C')
    fig.subplots_adjust(left=0.1,right=0.88,wspace=0.22,bottom=0.15,top=0.88)
    color_ax = fig.add_axes([0.91,0.17,0.018,0.65])
    fig.colorbar(im,cax=color_ax)
    fig.savefig(output/'figures/svm_search.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
