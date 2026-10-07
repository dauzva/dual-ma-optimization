import time
import numpy as np
import pandas as pd


def comsha(data:pd.DataFrame, oos_date: np.datetime64, portfolio_size = 30, min_threshold = 0.01, sharpes = None, max_allocation_per_instrument =1 / 20):
    """
    example:
        log = aportfolio.comsha(df1, oos_date = np.datetime64('2019-01-01'))
        plt.figure();sns.set()
        sns.lineplot(x = all_date[pidx], y= log[-1][3][pidx].cumsum(),linewidth=0.5)

    :param data:
    :param oos_date:
    :param portfolio_size:
    :param min_threshold:
    :param sharpes:
    :param max_allocation_per_instrument:
    :return:
    """
    z = data.astype('float32').values
    strat_names = data.columns.values
    all_date = np.array(data.index)

    t = time.time()
    ins_idx_s = 0
    ins_idx_e = (all_date >= oos_date).argmax()

    def ins_sharpe(data):
        return data[ins_idx_s:ins_idx_e].mean() / data[ins_idx_s:ins_idx_e].std() * 15.8745

    #print("=====================")
    if sharpes is None:
        sharpes = z[ins_idx_s:ins_idx_e].mean(axis=0) / z[ins_idx_s:ins_idx_e].std(axis=0) * np.sqrt(252)

    idx = np.argsort(-sharpes)  # descending

    all_symbols = np.array(['_'.join(a.split('_')[:2]) for a in strat_names])
    portfolio_symbols_dic = {key: 0 for key in all_symbols}

    sz = z.shape[1]
    already_added = set()
    portfolio_pnl = np.zeros(z.shape[0], dtype='float32')
    portfolio_sharpe = np.finfo('float32').min
    log = []
    already_added.add(0)

    symbol_allocations = {a: 0 for a in set(all_symbols)}
    all_port_sharpes = np.zeros(sz, dtype='float32')
    for j in range(portfolio_size):
        found_any = False
        for i in range(sz):
            new_portfolio_pnl = portfolio_pnl + z[:, idx[i]]
            new_portfolio_sharpe = ins_sharpe(new_portfolio_pnl)
            all_port_sharpes[i] = new_portfolio_sharpe
            allocation = symbol_allocations[all_symbols[idx[i]]]

            if new_portfolio_sharpe > portfolio_sharpe + min_threshold \
                    and i not in already_added \
                    and allocation / portfolio_size < max_allocation_per_instrument:
                symbol_allocations[all_symbols[idx[i]]] += 1
                #print(
                    #f"j: {j:<5}, i: {i:<5}, idx[i]: {idx[i]:<5}, sharpe: {portfolio_sharpe:<6.4}, new sharpe: {new_portfolio_sharpe:<6.4}, strat: {strat_names[idx[i]]} ")
                portfolio_sharpe = new_portfolio_sharpe
                portfolio_pnl = new_portfolio_pnl
                log.append((j, idx[i], portfolio_sharpe, portfolio_pnl))
                found_any = True
                already_added.add(i)
                break

        if found_any == False:
            #print("not found any :(")
            # print(f"{all_port_sharpes.max()} {all_port_sharpes.argmax()}")
            all_port_sharpes[list(already_added)] = np.finfo('float32').min
            i = all_port_sharpes.argmax()

            symbol_allocations[all_symbols[idx[i]]] += 1

            # reikia paimti ne new_portfolio_pnl
            new_portfolio_pnl = portfolio_pnl + z[:, idx[i]]
            new_portfolio_sharpe = ins_sharpe(new_portfolio_pnl)

            #print(
                #f"j: {j:<5}, i: {i:<5}, idx[i]: {idx[i]:<5}, sharpe: {portfolio_sharpe:<6.4}, new sharpe: {new_portfolio_sharpe:<6.4}, strat: {strat_names[idx[i]]} ")


            portfolio_sharpe = new_portfolio_sharpe
            portfolio_pnl = new_portfolio_pnl
            log.append((j, idx[i], portfolio_sharpe, portfolio_pnl))
            found_any = True
            already_added.add(i)


    #print("elapsed: {} seconds".format(time.time() - t))

    symbol_allocations2 = {}
    for a, b in symbol_allocations.items():
        if b > 0:
            symbol_allocations2[a] = b

    #print(symbol_allocations2)

    return log
