from app.core.config import settings
from experiments.evaluate import evaluate

def run():
    original=(
        settings.collab_weight,
        settings.popularity_weight,
        settings.behavior_weight,
        settings.temporal_weight,
    )

    configs=[
        ("Collaborative",1,0,0,0),
        ("CF+Popularity",.8,.2,0,0),
        ("CF+Behavior",.7,0,.3,0),
        ("Proposed Hybrid",.6,.1,.2,.1),
    ]

    for name,cf,pop,beh,temp in configs:
        settings.collab_weight=cf
        settings.popularity_weight=pop
        settings.behavior_weight=beh
        settings.temporal_weight=temp
        print(name,evaluate())

    settings.collab_weight,settings.popularity_weight,settings.behavior_weight,settings.temporal_weight=original

if __name__=="__main__":
    run()
