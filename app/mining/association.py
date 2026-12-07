from mlxtend.frequent_patterns import apriori,association_rules

def mine_rules(basket,min_support=.02,min_confidence=.2):
    frequent=apriori(basket.astype(bool),min_support=min_support,use_colnames=True)
    if frequent.empty:return frequent,None
    rules=association_rules(frequent,metric="confidence",
                            min_threshold=min_confidence)
    return frequent,rules
