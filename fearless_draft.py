
series_winner = []
series_red_config = []
series_blue_config = []
threshold = 3

# series_input = dict(winner = red/blue, red_team =, blue_team =)

avail_champions = []
prev_champions = []
blocked_champions = []

def game_simulation():
    turn = "red"
    while (series_winner.count("red") <= threshold 
        and series_winner.count("blue") <= threshold):
        while series_red_config.count < 5 or series_blue_config < 5:
            if turn == "red":


def champion_selection(champion, team):
    picked = False
    while picked == False:
        if (champion in prev_champions
            or champion in blocked_champions):
            print("Rejected")
        else:
            picked == True
            if team == "red":
                series_red_config.append(champion)
            elif team == "blue":
                series_blue_config.append(champion)
            prev_champions.append(champion)
            avail_champions.remove(champion)


    
    








