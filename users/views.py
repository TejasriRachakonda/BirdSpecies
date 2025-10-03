from django.shortcuts import render, HttpResponse
from django.contrib import messages
import subprocess
import os
from collections import Counter
from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from django.conf import settings
import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
from keras.models import load_model
import io
from PIL import Image
from keras.models import model_from_json
from keras.layers import Input
from .utils import precision, recall, f1_score

from sklearn.metrics import confusion_matrix

import urllib, base64

from django.core.files.storage import FileSystemStorage
import torch
import torch.nn as nn




# Create your views here.


def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})

def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(
                loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def UserHome(request):

    return render(request, 'users/UserHomePage.html', {})



def to_device(data, device):
    """Move tensor(s) to chosen device"""
    if isinstance(data, (list,tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)

def get_default_device():
    """Pick GPU if available, else CPU"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')
    

def conv_block(in_channels, out_channels, activation=False, pool=False):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), 
              nn.BatchNorm2d(out_channels)]
    if activation: layers.append(nn.ReLU(inplace=True))
    if pool: layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)



class ResNet34(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=7, stride=1, padding=4),
            nn.BatchNorm2d(64),nn.MaxPool2d(2), nn.ReLU(inplace=True))
           
        self.res1 = nn.Sequential(conv_block(64, 64,activation=True), conv_block(64, 64))
        self.res2 = nn.Sequential(conv_block(64, 64,activation=True), conv_block(64, 64))
        self.res3 = nn.Sequential(conv_block(64, 64,activation=True), conv_block(64, 64))
        self.downsample1=nn.Sequential(conv_block(64, 128,pool=True)) 
        self.res4 = nn.Sequential(conv_block(64, 128,activation=True, pool=True),
                                  conv_block(128,128))
        self.res5 = nn.Sequential(conv_block(128, 128,activation=True), conv_block(128, 128))
        self.res6 = nn.Sequential(conv_block(128, 128,activation=True), conv_block(128, 128))
        self.res7 = nn.Sequential(conv_block(128, 128,activation=True), conv_block(128, 128))
        self.res8 = nn.Sequential(conv_block(128, 256,activation=True, pool=True),
                                  conv_block(256,256))
        self.downsample2 = nn.Sequential(conv_block(128, 256,pool=True))
        self.res9 = nn.Sequential(conv_block(256, 256,activation=True), conv_block(256, 256))
        self.res10 = nn.Sequential(conv_block(256, 256,activation=True), conv_block(256, 256))
        self.res11 = nn.Sequential(conv_block(256, 256,activation=True), conv_block(256, 256))
        self.res12 = nn.Sequential(conv_block(256, 256,activation=True), conv_block(256, 256))
        self.res13 = nn.Sequential(conv_block(256, 256,activation=True), conv_block(256, 256))
        self.res14 = nn.Sequential(conv_block(256, 512,activation=True, pool=True),
                                   conv_block(512,512))
        
        self.downsample3 = nn.Sequential(conv_block(256, 512,pool=True))
        self.res15 = nn.Sequential(conv_block(512, 512,activation=True), conv_block(512, 512))
        self.res16 = nn.Sequential(conv_block(512, 512,activation=True), conv_block(512, 512,activation=True))

        self.classifier = nn.Sequential(nn.AdaptiveMaxPool2d((1,1)), 
                                        nn.Flatten(), 
                                        nn.Dropout(0.17),
                                        nn.Linear(512, num_classes))
      
        
    def forward(self, xb):
        out = self.conv1(xb)
        out = self.res1(out) + out
        out = self.res2(out) + out
        out = self.res3(out) + out
        out = self.downsample1(out) +self.res4(out)
        out = self.res5(out) + out
        out = self.res6(out) + out
        out = self.res7(out) + out
        out = self.downsample2(out) +self.res8(out)
        out = self.res9(out) + out
        out = self.res10(out) + out
        out = self.res11(out) + out
        out = self.res12(out) + out
        out = self.res13(out) + out
        out = self.downsample3(out) + self.res14(out) 
        out = self.res15(out) + out
        out = self.res16(out) + out
        out = self.classifier(out)
        return (out)


bird_name_map = {
    0: {'name': 'ABBOTTS BABBLER', 'description': 'A small, secretive bird found in tropical forests, known for its melodious calls and active foraging behavior.'},
    1: {'name': 'ABBOTTS BOOBY', 'description': 'A large seabird native to Christmas Island, recognized for its long wings, black-and-white plumage, and unique courtship displays.'},
    2: {'name': 'ABYSSINIAN GROUND HORNBILL', 'description': 'A large terrestrial bird with striking red facial skin, commonly found in African savannas, known for its deep booming calls.'},
    3: {'name': 'AFRICAN CROWNED CRANE', 'description': 'A majestic crane with a golden crown of feathers, often seen in wetlands and grasslands of Africa, performing elaborate dances during courtship.'},
    4: {'name': 'AFRICAN EMERALD CUCKOO', 'description': 'A brightly colored cuckoo with a striking green back and yellow underparts, known for its repetitive and flute-like calls in African forests.'},
    5: {'name': 'AFRICAN FIREFINCH', 'description': 'A small, red-colored finch found in the savannas and woodlands of sub-Saharan Africa, often seen foraging for seeds in pairs or small groups.'},
    6: {'name': 'AFRICAN OYSTER CATCHER', 'description': 'A coastal bird with black plumage and a bright red beak, known for feeding on shellfish along African shores by expertly opening mollusks.'},
    7: {'name': 'AFRICAN PIED HORNBILL', 'description': 'A distinctive black-and-white hornbill found in West and Central Africa, known for its loud calls and strong social bonds in forest habitats.'},
    8: {'name': 'ALBATROSS', 'description': 'A large seabird with the longest wingspan of any bird, capable of gliding over oceans for hours without flapping its wings, symbolizing endurance and freedom.'},
    9: {'name': 'ALBERTS TOWHEE', 'description': 'A rare, ground-dwelling bird native to the southwestern United States, with a distinctive rusty brown color and a preference for dense undergrowth.'},
    10: {'name': 'ALEXANDRINE PARAKEET', 'description': 'A vibrant green parakeet with a red beak and a distinctive black-and-rose ring around its neck, popular as a pet due to its intelligence and mimicry skills.'},
    11: {'name': 'AMERICAN AVOCET', 'description': 'A striking wading bird with a long, upturned bill and elegant black-and-white plumage, found in wetlands across North America.'},
    12: {'name': 'AMERICAN BITTERN', 'description': 'A well-camouflaged heron with a booming call, known for its ability to blend into reeds and marsh vegetation while hunting fish and amphibians.'},
    13: {'name': 'AMERICAN FLAMINGO', 'description': 'A tall, pink-colored wading bird that gets its vibrant hue from its diet of shrimp and algae, known for its social nature and synchronized group movements.'},
    14: {'name': 'AMERICAN GOLDFINCH', 'description': 'A bright yellow songbird found in North America, known for its cheerful song, acrobatic flight, and love for thistle seeds.'},
    15: {'name': 'AMERICAN KESTREL', 'description': 'The smallest falcon in North America, displaying striking blue and orange plumage, often seen hovering while hunting insects and small prey.'},
    16: {'name': 'AMERICAN PIPIT', 'description': 'A slender, ground-dwelling songbird with brown plumage, commonly seen in open fields and meadows, wagging its tail as it forages.'},
    17: {'name': 'AMERICAN REDSTART', 'description': 'A striking black-and-orange warbler known for its agile, fluttering movements as it catches insects in midair during migration.'},
    18: {'name': 'ANDEAN CONDOR', 'description': 'One of the world’s largest flying birds, soaring over South American mountains and plains, recognized by its impressive wingspan and bald head.'},
    19: {'name': 'ANNAS HUMMINGBIRD', 'description': 'A dazzling hummingbird with iridescent pink and green feathers, capable of rapid wingbeats and hovering while feeding on nectar.'},
    20: {'name': 'ARCTIC TERN', 'description': 'A small seabird that undertakes the longest migration of any bird, traveling from the Arctic to the Antarctic and back each year.'},
    21: {'name': 'AMERICAN WIGEON', 'description': 'A dabbling duck found in North America, known for its distinctive white forehead and green eye stripe in males.'},
    22: {'name': 'AMETHYST WOODSTAR', 'description': 'A tiny hummingbird with iridescent amethyst-colored throat feathers, commonly found in South America.'},
    23: {'name': 'ANDEAN GOOSE', 'description': 'A large, white goose native to the high-altitude regions of the Andes, often seen near lakes and rivers.'},
    24: {'name': 'ANDEAN LAPWING', 'description': 'A wading bird found in the Andean highlands, recognized by its black-and-white plumage and sharp call.'},
    25: {'name': 'ANDEAN SISKIN', 'description': 'A small finch with striking yellow and black plumage, native to the mountainous forests of South America.'},
    26: {'name': 'ANHINGA', 'description': 'Also known as the "snakebird" due to its long neck, it is a waterbird that spears fish with its sharp beak.'},
    27: {'name': 'ANIANIAU', 'description': 'A rare Hawaiian honeycreeper with bright yellow plumage, known for feeding on nectar from native flowers.'},
    28: {'name': 'ANNAS HUMMINGBIRD', 'description': 'A medium-sized hummingbird native to the western United States, famous for its dazzling pink-red throat feathers.'},
    29: {'name': 'ANTBIRD', 'description': 'A family of small, insectivorous birds found in Central and South America, often following army ant swarms for food.'},
    30: {'name': 'ANTILLEAN EUPHONIA', 'description': 'A small songbird with bright yellow and deep blue plumage, found in the Caribbean islands.'},
    31: {'name': 'APAPANE', 'description': 'A Hawaiian forest bird with vibrant red plumage and a curved bill, often seen feeding on nectar from ohia flowers.'},
    32: {'name': 'APOSTLEBIRD', 'description': 'A highly social, grayish-brown bird native to Australia, known for moving in noisy flocks.'},
    33: {'name': 'ARARIPE MANAKIN', 'description': 'A critically endangered bird from Brazil with striking red, black, and white plumage, found only in a small region.'},
    34: {'name': 'ASHY STORM PETREL', 'description': 'A small seabird of the Pacific Ocean, known for its dark gray plumage and nocturnal foraging habits.'},
    35: {'name': 'ASHY THRUSHBIRD', 'description': 'A ground-dwelling bird with a muted gray-brown color, commonly found in forests of Southeast Asia.'},
    36: {'name': 'ASIAN CRESTED IBIS', 'description': 'A rare wading bird with a distinctive white body, red face, and long, curved bill, found in East Asia.'},
    37: {'name': 'ASIAN DOLLARD BIRD', 'description': 'A colorful bird with a broad bill, known for its iridescent blue and green feathers, found in tropical forests.'},
    38: {'name': 'AUCKLAND SHAQ', 'description': 'A seabird endemic to the Auckland Islands, known for its strong flight abilities and dark plumage.'},
    39: {'name': 'AUSTRAL CANASTERO', 'description': 'A small passerine bird found in South America’s scrublands, characterized by its brown streaky feathers.'},
    40: {'name': 'AUSTRALASIAN FIGBIRD', 'description': 'A medium-sized fruit-eating bird with a bright yellow belly and red facial skin, common in Australia and Papua New Guinea.'},
    41: {'name': 'AVADAVAT', 'description': 'Also known as the strawberry finch, this small red and black bird is famous for its vibrant breeding plumage.'},
    42: {'name': 'AZARAS SPINETAIL', 'description': 'A brownish bird with a spiky tail, found in South American forests and scrublands.'},
    43: {'name': 'AZURE BREASTED PITTA', 'description': 'A vividly colored bird with bright blue, green, and red plumage, found in Southeast Asian forests.'},
    44: {'name': 'AZURE JAY', 'description': 'A striking blue corvid native to Brazil, known for its intelligence and social behavior.'},
    45: {'name': 'AZURE TANAGER', 'description': 'A small songbird with stunning blue and black plumage, native to South American rainforests.'},
    46: {'name': 'AZURE TIT', 'description': 'A beautiful white and blue tit species found in Russia and Central Asia, often seen in woodlands.'},
    47: {'name': 'BAIKAL TEAL', 'description': 'A migratory duck species with an intricate green and gold facial pattern, breeding in Siberia.'},
    48: {'name': 'BALD EAGLE', 'description': 'The national bird of the United States, a powerful bird of prey with a white head and impressive wingspan.'},
    49: {'name': 'BALD IBIS', 'description': 'A rare wading bird with a bald, red head and dark iridescent feathers, once widespread in Europe and the Middle East.'},
    50: {'name': 'BALI STARLING', 'description': 'A critically endangered bird with pure white plumage and striking blue skin around the eyes, found only on Bali.'},
    51: {'name': 'BALTIMORE ORIOLE', 'description': 'A brightly colored songbird with striking orange and black plumage, commonly found in North America.'},
    52: {'name': 'BANANAQUIT', 'description': 'A small, nectar-feeding bird native to tropical and subtropical regions of the Americas, recognized for its curved bill.'},
    53: {'name': 'BAND TAILED GUAN', 'description': 'A large, tree-dwelling bird from Central and South America, known for its brown plumage and long tail.'},
    54: {'name': 'BANDED BROADBILL', 'description': 'A vividly colored bird found in Southeast Asia, characterized by its large bill and striking black-and-yellow banded body.'},
    55: {'name': 'BANDED PITA', 'description': 'A beautiful ground-dwelling bird with vibrant plumage, found in the forests of Indonesia and Papua New Guinea.'},
    56: {'name': 'BANDED STILT', 'description': 'A wading bird native to Australia, recognized by its long pink legs and black band across the chest.'},
    57: {'name': 'BAR-TAILED GODWIT', 'description': 'A long-distance migratory shorebird with a distinctive upturned bill and remarkable endurance in flight.'},
    58: {'name': 'BARN OWL', 'description': 'A widespread nocturnal predator known for its heart-shaped face, silent flight, and eerie screeching call.'},
    59: {'name': 'BARN SWALLOW', 'description': 'A highly agile bird with a forked tail and glossy blue back, often seen darting through the air catching insects.'},
    60: {'name': 'BARRED PUFFBIRD', 'description': 'A stocky, large-headed bird found in Central and South America, known for its puffed-up appearance and slow movements.'},
    61: {'name': 'BARROWS GOLDENEYE', 'description': 'A striking black-and-white diving duck with a golden eye, commonly found in North American lakes and rivers.'},
    62: {'name': 'BAY-BREASTED WARBLER', 'description': 'A small migratory songbird with a rusty-red breast, breeding in North American boreal forests.'},
    63: {'name': 'BEARDED BARBET', 'description': 'A colorful, stout-billed bird from Africa with thick black bristles around its beak and a striking red and black plumage.'},
    64: {'name': 'BEARDED BELLBIRD', 'description': 'A tropical bird from South America known for its loud, bell-like calls and beard-like wattles on its face.'},
    65: {'name': 'BEARDED REEDLING', 'description': 'A small, agile bird found in European reed beds, recognized for its long tail and distinctive mustache-like facial markings.'},
    66: {'name': 'BELTED KINGFISHER', 'description': 'A fish-eating bird with a large head, shaggy crest, and striking blue-gray and white coloration, often seen diving into water.'},
    67: {'name': 'BIRD OF PARADISE', 'description': 'A group of exotic birds from New Guinea, famous for their elaborate courtship dances and extravagant plumage.'},
    68: {'name': 'BLACK & YELLOW BROADBILL', 'description': 'A small, colorful bird from Southeast Asia with a bright yellow belly, black upperparts, and a large blue bill.'},
    69: {'name': 'BLACK BAZA', 'description': 'A small raptor with striking black and white markings, commonly found in Southeast Asia’s forests.'},
    70: {'name': 'BLACK COCKATOO', 'description': 'A large, intelligent parrot from Australia, recognized for its black feathers and loud, echoing calls.'},
    71: {'name': 'BLACK FRANCOLIN', 'description': 'A ground-dwelling game bird with a distinctive black-and-white speckled pattern and a loud, whistling call.'},
    72: {'name': 'BLACK SKIMMER', 'description': 'A unique seabird with an elongated lower mandible, used for skimming the water’s surface to catch fish.'},
    73: {'name': 'BLACK SWAN', 'description': 'A graceful waterbird native to Australia, known for its entirely black plumage and striking red beak.'},
    74: {'name': 'BLACK TAIL CRAKE', 'description': 'A secretive marsh bird from South America, typically found in dense undergrowth near water.'},
    75: {'name': 'BLACK THROATED BUSHTIT', 'description': 'A tiny, lively songbird with a black throat and a white eye-ring, often found in small, noisy flocks.'},
    76: {'name': 'BLACK THROATED WARBLER', 'description': 'A small migratory warbler with bold black-and-white stripes, commonly seen in North American forests.'},
    77: {'name': 'BLACK VENTED SHEARWATER', 'description': 'A fast-flying seabird with a streamlined body, found along the Pacific coasts of North and Central America.'},
    78: {'name': 'BLACK VULTURE', 'description': 'A scavenger bird with a featherless black head and broad wings, often seen soaring in search of carrion.'},
    79: {'name': 'BLACK-CAPPED CHICKADEE', 'description': 'A friendly, small songbird with a distinctive black cap and a cheerful, whistling call.'},
    80: {'name': 'BLACK-NECKED GREBE', 'description': 'A striking waterbird with a black neck, golden ear tufts, and bright red eyes during breeding season.'},
    81: {'name': 'BLACK-THROATED SPARROW', 'description': 'A desert-adapted sparrow with bold black-and-white facial markings, found in arid regions of North America.'},
    82: {'name': 'BLACKBURNIAN WARBLER', 'description': 'A strikingly beautiful songbird with fiery orange plumage, found in North American forests.'},
    83: {'name': 'BLONDE CRESTED WOODPECKER', 'description': 'A striking woodpecker from South America with a long, yellow crest and black-and-white plumage.'},
    84: {'name': 'BLOOD PHEASANT', 'description': 'A high-altitude pheasant with striking red facial and feather markings, native to the Himalayas.'},
    85: {'name': 'BLUE COAU', 'description': 'A long-tailed tropical bird from Central and South America, known for its vibrant blue plumage and distinct calls.'},
    86: {'name': 'BLUE DACNIS', 'description': 'A small, bright blue songbird found in South American forests, often feeding on nectar and insects.'},
    87: {'name': 'BLUE GROUSE', 'description': 'A large forest-dwelling grouse from North America, known for its deep, hooting calls during courtship displays.'},
    88: {'name': 'BLUE HERON', 'description': 'A tall, graceful wading bird with long legs and a sharp beak, commonly seen in wetlands across North America.'},
    89: {'name': 'BLUE MALKOHA', 'description': 'A striking blue-feathered cuckoo species native to Southeast Asia, known for its unique, elongated tail.'},
    90: {'name': 'BLUE THROATED TOUCANET', 'description': 'A small, green toucan species with a distinctive blue throat and a large, curved bill.'},
    91: {'name': 'BOBOLINK', 'description': 'A migratory songbird with a bubbly, metallic song and distinctive black-and-white plumage during breeding season.'},
    92: {'name': 'BORNEAN BRISTLEHEAD', 'description': 'A rare and distinctive bird from Borneo with bright red plumage and bristle-like feathers on its head.'},
    93: {'name': 'BORNEAN LEAFBIRD', 'description': 'A vibrant green songbird found in Bornean forests, known for its melodious calls and nectar-feeding behavior.'},
    94: {'name': 'BORNEAN PHEASANT', 'description': 'A beautiful and elusive pheasant endemic to Borneo, featuring intricate plumage and secretive forest habits.'},
    95: {'name': 'BRANDT CORMORANT', 'description': 'A large seabird native to North America, recognized for its dark plumage and expert diving skills.'},
    96: {'name': 'BREWER\'S BLACKBIRD', 'description': 'A glossy black songbird found in North America, often seen in open fields and urban areas.'},
    97: {'name': 'BROWN CREEPER', 'description': 'A small, tree-climbing bird with camouflaged brown plumage, using its stiff tail for support while foraging.'},
    98: {'name': 'BROWN NODDY', 'description': 'A medium-sized seabird with a chocolate-brown body and white forehead, known for nesting in tropical islands.'},
    99: {'name': 'BROWN THRASHER', 'description': 'A reddish-brown songbird with a long tail, famous for its varied and complex song repertoire.'},
    100: {'name': 'BUFFLEHEAD', 'description': 'A small diving duck with a striking white head patch, often seen in North American lakes and coastal waters.'},
    101: {'name': 'BULWER\'S PHEASANT', 'description': 'A rare pheasant species from Borneo with long tail feathers and bright blue facial wattles.'},
    102: {'name': 'BURCHELL\'S COURSER', 'description': 'A swift-moving bird from Africa, adapted to dry, open habitats where it forages on the ground.'},
    103: {'name': 'BUSH TURKEY', 'description': 'A large, ground-dwelling Australian bird known for its mound-building nests and distinctive red head.'},
    104: {'name': 'CAATINGA CACHOLOTE', 'description': 'A hardy songbird from Brazil’s Caatinga region, known for its loud, raspy calls and stick nests.'},
    105: {'name': 'CACTUS WREN', 'description': 'The largest wren in North America, found in desert regions, often building nests in cacti for protection.'},
    106: {'name': 'CALIFORNIA CONDOR', 'description': 'One of the world’s largest and rarest flying birds, with an immense wingspan and a bald head.'},
    107: {'name': 'CALIFORNIA GULL', 'description': 'A medium-sized gull with a black ring on its yellow bill, commonly found near lakes and coastal regions.'},
    108: {'name': 'CALIFORNIA QUAIL', 'description': 'A plump, small game bird with a distinctive curled head plume, commonly found in scrublands.'},
    109: {'name': 'CAMPO FLICKER', 'description': 'A striking woodpecker species from South America, with bold black-and-yellow markings and a loud call.'},
    110: {'name': 'CANARY', 'description': 'A small, bright yellow songbird from the Canary Islands, prized for its melodious singing ability.'},
    111: {'name': 'CAPE GLOSSY STARLING', 'description': 'A stunning, iridescent blue-green starling found in Africa, known for its bright yellow eyes.'},
    112: {'name': 'CAPE LONGCLAW', 'description': 'A ground-dwelling bird from Africa, resembling a meadowlark with its bright orange throat and black markings.'},
    113: {'name': 'CAPE MAY WARBLER', 'description': 'A small warbler with yellow and black streaks, often seen feeding on nectar and insects.'},
    114: {'name': 'CAPE ROCK THRUSH', 'description': 'A beautiful songbird with a rust-colored breast and grayish head, found in rocky habitats of Africa.'},
    115: {'name': 'CAPPED HERON', 'description': 'A tropical heron with a distinctive black cap, pale yellow body, and striking blue bill.'},
    116: {'name': 'CAPUCHINBIRD', 'description': 'A bizarre-looking bird from South America, known for its monk-like brown plumage and eerie, cow-like calls.'},
    117: {'name': 'CARMINE BEE-EATER', 'description': 'A strikingly colorful bird with bright red plumage, commonly seen catching insects in flight.'},
    118: {'name': 'CASPIAN TERN', 'description': 'The world’s largest tern species, with a powerful red bill and black cap, often seen diving for fish.'},
    119: {'name': 'CASSOWARY', 'description': 'A large, flightless bird with a striking blue head, powerful legs, and a helmet-like casque.'},
    120: {'name': 'CEDAR WAXWING', 'description': 'A sleek, social bird with silky plumage and a black mask, often seen in fruiting trees.'},
    121: {'name': 'CERULEAN WARBLER', 'description': 'A small songbird with brilliant blue plumage, found in North American forests during breeding season.'},
    122: {'name': 'CHARA DE COLLAR', 'description': 'A South American bird with a striking blue and white plumage, known for its agile flight and melodious song.'},
    123: {'name': 'CHATTERING LORY', 'description': 'A highly vocal and colorful parrot species from Indonesia, known for its red and green feathers.'},
    124: {'name': 'CHESTNUT-BELLIED EUPHONIA', 'description': 'A small, brightly colored songbird from Central and South America, with a sweet, warbling song.'},
    125: {'name': 'CHINESE BAMBOO PARTRIDGE', 'description': 'A beautifully patterned ground-dwelling bird found in China, often hiding in bamboo forests.'},
    126: {'name': 'CHINESE POND HERON', 'description': 'A medium-sized heron with striking breeding plumage, commonly found in wetlands across Asia.'},
    127: {'name': 'CHIPPING SPARROW', 'description': 'A small, active sparrow with a rust-colored cap, often seen foraging on the ground in open areas.'},
    128: {'name': 'CHUCAO TAPACULO', 'description': 'A secretive bird from South America, known for its loud, repeated calls and preference for dense forests.'},
    129: {'name': 'CHUKAR PARTRIDGE', 'description': 'A robust game bird with a striking black-and-white face pattern, native to rocky hillsides in Eurasia.'},
    130: {'name': 'CINNAMON ATTILA', 'description': 'A tropical flycatcher species with warm cinnamon-colored plumage, found in Central and South America.'},
    131: {'name': 'CINNAMON FLYCATCHER', 'description': 'A small flycatcher with a rich brownish-orange color, often seen perching in open woodlands.'},
    132: {'name': 'CINNAMON TEAL', 'description': 'A small duck species with deep reddish-brown plumage, commonly found in wetlands of North America.'},
    133: {'name': 'CLARK\'S NUTCRACKER', 'description': 'A highly intelligent bird from North America, known for its role in seed dispersal of pine forests.'},
    134: {'name': 'COCK OF THE ROCK', 'description': 'A brilliantly colored bird from South America, famous for its bright orange plumage and courtship displays.'},
    135: {'name': 'COCKATOO', 'description': 'A highly social parrot species known for its expressive crest and strong beak, commonly found in Australia.'},
    136: {'name': 'COLLARED ARACARI', 'description': 'A small toucan with a strikingly colorful bill, native to Central and South American rainforests.'},
    137: {'name': 'COMMON FIRECREST', 'description': 'A tiny songbird with a fiery orange crest, found in European woodlands.'},
    138: {'name': 'COMMON GRACKLE', 'description': 'A glossy blackbird with iridescent feathers, often seen in large, noisy flocks.'},
    139: {'name': 'COMMON HOUSE MARTIN', 'description': 'A small migratory bird with glossy blue-black plumage, known for its agile flight and mud-built nests.'},
    140: {'name': 'COMMON IORA', 'description': 'A small, brightly colored songbird with striking yellow and black plumage, commonly found in tropical forests and gardens.'},
    141: {'name': 'COMMON LOON', 'description': 'A large diving bird with a striking black-and-white pattern, known for its haunting calls on northern lakes.'},
    142: {'name': 'COMMON POORWILL', 'description': 'A nocturnal bird with excellent camouflage, known for its ability to enter a hibernation-like state during cold weather.'},
    143: {'name': 'COMMON STARLING', 'description': 'A highly social and vocal bird with iridescent plumage, often seen forming large, synchronized flocks.'},
    144: {'name': 'COPPERY TAILED COUCAL', 'description': 'A striking bird with copper-colored tail feathers, known for its secretive nature and preference for dense vegetation.'},
    145: {'name': 'CRAB PLOVER', 'description': 'A unique wading bird with a strong black bill, specializing in hunting crabs along coastal shores.'},
    146: {'name': 'CRANE HAWK', 'description': 'A medium-sized raptor with long legs and flexible joints, allowing it to reach into tree holes to catch prey.'},
    147: {'name': 'CREAM COLORED WOODPECKER', 'description': 'A distinctive pale woodpecker found in South America, known for its striking coloration and strong pecking ability.'},
    148: {'name': 'CRESTED AUKLET', 'description': 'A seabird with an unusual feather crest, known for its elaborate courtship displays and strong oceanic flight.'},
    149: {'name': 'CRESTED CARACARA', 'description': 'A bold and intelligent bird of prey, often seen scavenging or hunting in open habitats of the Americas.'},
    150: {'name': 'CRESTED COUA', 'description': 'A colorful and long-tailed bird from Madagascar, known for its soft calls and unique nesting habits.'},
    151: {'name': 'CRESTED FIREBACK', 'description': 'A striking pheasant species with iridescent plumage and elaborate tail feathers, native to Southeast Asian forests.'},
    152: {'name': 'CRESTED KINGFISHER', 'description': 'A large and powerful kingfisher with a shaggy crest, often found along rivers and streams in Asia.'},
    153: {'name': 'CRESTED NUTHATCH', 'description': 'A small, agile bird that clings to tree trunks and branches, known for its distinctive crest and habit of foraging upside down.'},
    154: {'name': 'CRESTED OROPENDOLA', 'description': 'A large, social bird known for its hanging woven nests and melodious calls in tropical forests of South America.'},
    155: {'name': 'CRESTED SHRIKETIT', 'description': 'An uncommon and striking bird with a powerful bill, found in the woodlands of Australia.'},
    156: {'name': 'CRIMSON CHAT', 'description': 'A small, strikingly red-plumaged bird native to Australia, known for its nomadic behavior in arid regions.'},
    157: {'name': 'CRIMSON SUNBIRD', 'description': 'A vibrant and energetic nectar-feeding bird, often compared to hummingbirds due to its iridescent plumage and fast flight.'},
    158: {'name': 'CROW', 'description': 'A highly intelligent and adaptable bird, known for its problem-solving skills, complex vocalizations, and strong social bonds.'},
    159: {'name': 'CROWNED PIGEON', 'description': 'A large and spectacular pigeon species with an ornate crest, native to the forests of New Guinea.'},
    160: {'name': 'CUBAN TODY', 'description': 'A tiny and vividly colored bird with a short, stocky build, native to the forests of Cuba.'},
    161: {'name': 'CUBAN TROGON', 'description': 'A beautiful and iridescent bird, the national bird of Cuba, featuring a striking red belly and blue-green upperparts.'},
    162: {'name': 'CURL CRESTED ARACURI', 'description': 'A striking South American toucan relative with a curled crest of feathers and a long, curved bill for fruit eating.'},
    163: {'name': 'D-ARNAUDS BARBET', 'description': 'A stout African bird with a thick bill, known for its drumming calls and habit of nesting in tree holes.'},
    164: {'name': 'DALMATIAN PELICAN', 'description': 'One of the world’s largest freshwater birds, with a massive bill and stunning white plumage during breeding season.'},
    165: {'name': 'DARJEELING WOODPECKER', 'description': 'A striking woodpecker species native to the Himalayas, known for its red crown and strong drumming calls.'},
    166: {'name': 'DARK EYED JUNCO', 'description': 'A small North American sparrow with a distinctive dark head, often seen foraging on the ground in winter months.'},
    167: {'name': 'DARWINS FLYCATCHER', 'description': 'A small and endangered bird found in the Galápagos Islands, named after Charles Darwin for its evolutionary significance.'},
    168: {'name': 'DAURIAN REDSTART', 'description': 'A strikingly colored bird with bright orange and black plumage, commonly found in open woodlands and gardens in Asia.'},
    169: {'name': 'DEMOISELLE CRANE', 'description': 'A graceful and elegant crane species, known for its long migratory journeys and striking courtship dances.'},
    170: {'name': 'DOUBLE BARRED FINCH', 'description': 'A small and sociable bird with distinctive black-and-white barring on its face and body, native to Australia.'},
    171: {'name': 'DOUBLE BRESTED CORMARANT', 'description': 'A large waterbird known for its long neck and excellent diving skills, often seen drying its wings in the sun.'},
    172: {'name': 'DOUBLE EYED FIG PARROT', 'description': 'A tiny and colorful parrot from New Guinea, named for the bright patches around its eyes.'},
    173: {'name': 'DOWNY WOODPECKER', 'description': 'A small, agile woodpecker with a black-and-white pattern, commonly found in North American forests and gardens.'},
    174: {'name': 'DUSKY LORY', 'description': 'A lively and social parrot with dark plumage and bright orange highlights, native to New Guinea.'},
    175: {'name': 'DUSKY ROBIN', 'description': 'A small, unobtrusive robin species found in Tasmania, preferring dense undergrowth for nesting.'},
    176: {'name': 'EARED PITA', 'description': 'A colorful and secretive ground-dwelling bird from Southeast Asia, named for its ear-like tufts of feathers.'},
    177: {'name': 'EASTERN BLUEBIRD', 'description': 'A small thrush with vibrant blue plumage, commonly seen in open woodlands and meadows in North America.'},
    178: {'name': 'EASTERN BLUEBONNET', 'description': 'A colorful parrot species from Australia, known for its beautiful blue face and gentle nature.'},
    179: {'name': 'EASTERN GOLDEN WEAVER', 'description': 'A striking yellow songbird found in Africa, famous for its intricate nest-weaving skills.'},
    180: {'name': 'EASTERN MEADOWLARK', 'description': 'A grassland bird with bright yellow plumage and a cheerful song, often seen perched on fence posts.'},
    181: {'name': 'EASTERN ROSELLA', 'description': 'A vividly colored parrot with red, yellow, and blue plumage, native to Australia and Tasmania.'},
    182: {'name': 'EASTERN TOWEE', 'description': 'A bold and striking songbird known for its loud "drink-your-tea" call and ground-scratching foraging habits.'},
    183: {'name': 'EASTERN WIP POOR WILL', 'description': 'A nocturnal bird with excellent camouflage, named for its distinctive and repetitive call.'},
    184: {'name': 'ECUADORIAN HILLSTAR', 'description': 'A high-altitude hummingbird species with iridescent colors, found in the Andean mountains of Ecuador.'},
    185: {'name': 'EGYPTIAN GOOSE', 'description': 'A large, colorful waterfowl native to Africa, often found near rivers and lakes.'},
    186: {'name': 'ELEGANT TROGON', 'description': 'A striking bird with vibrant red and green plumage, commonly found in Mexico and the southwestern U.S.'},
    187: {'name': 'ELLIOTS PHEASANT', 'description': 'A beautifully patterned pheasant native to China, known for its long tail and intricate markings.'},
    188: {'name': 'EMERALD TANAGER', 'description': 'A dazzling green tanager from South America, often seen in tropical forests.'},
    189: {'name': 'EMPEROR PENGUIN', 'description': 'The tallest and heaviest of all penguin species, famous for enduring the harsh Antarctic winter.'},
    190: {'name': 'EMU', 'description': 'A large, flightless bird native to Australia, known for its speed and strong legs.'},
    191: {'name': 'ENGGANO MYNA', 'description': 'A rare, dark-feathered starling found on Enggano Island, Indonesia.'},
    192: {'name': 'EURASIAN BULLFINCH', 'description': 'A stocky, brightly colored songbird with a distinctive black cap and pinkish-red underparts.'},
    193: {'name': 'EURASIAN GOLDEN ORIOLE', 'description': 'A striking yellow and black songbird found across Europe and Asia, known for its melodious calls.'},
    194: {'name': 'EURASIAN MAGPIE', 'description': 'A highly intelligent bird with black-and-white plumage, often associated with folklore and myths.'},
    195: {'name': 'EUROPEAN GOLDFINCH', 'description': 'A small, brightly colored finch with a red face and black-and-yellow wings, commonly seen in gardens.'},
    196: {'name': 'EUROPEAN TURTLE DOVE', 'description': 'A delicate, migratory dove species with soft brown plumage, famous for its gentle cooing.'},
    197: {'name': 'EVENING GROSBEAK', 'description': 'A large finch with a thick bill, found in North America, recognized for its striking yellow and black plumage.'},
    198: {'name': 'FAIRY BLUEBIRD', 'description': 'A vibrant blue bird with red eyes, native to the dense forests of Southeast Asia.'},
    199: {'name': 'FAIRY PENGUIN', 'description': 'The smallest species of penguin, also known as the little blue penguin, found along the coasts of Australia and New Zealand.'},
    200: {'name': 'FAIRY TERN', 'description': 'A delicate seabird with pure white plumage and black eyes, known for nesting on tree branches.'},
    201: {'name': 'FAN TAILED WIDOW', 'description': 'A small African bird with a distinctive fan-shaped tail, known for its elaborate mating displays.'},
    202: {'name': 'FASCIATED WREN', 'description': 'A medium-sized wren from South America, known for its barred plumage and melodious song.'},
    203: {'name': 'FIERY MINIVET', 'description': 'A brightly colored bird from South Asia, known for its vibrant red and orange plumage and insect-catching skills.'},
    204: {'name': 'FIORDLAND PENGUIN', 'description': 'A shy penguin from New Zealand, recognized by its yellow eyebrow stripe and forest nesting habits.'},
    205: {'name': 'FIRE TAILLED MYZORNIS', 'description': 'A small bird from the Himalayas, known for its green body and striking red tail.'},
    206: {'name': 'FLAME BOWERBIRD', 'description': 'A striking orange and red bird from New Guinea, known for its elaborate courtship displays and bower-building behavior.'},
    207: {'name': 'FLAME TANAGER', 'description': 'A colorful songbird from South America, known for its bright red and black plumage.'},
    208: {'name': 'FRIGATE', 'description': 'A large seabird with a long wingspan and distinctive red throat pouch, known for its ability to soar for hours.'},
    209: {'name': 'GAMBELS QUAIL', 'description': 'A ground-dwelling bird from the southwestern US, known for its forward-curving head plume.'},
    210: {'name': 'GANG GANG COCKATOO', 'description': 'A small, gray cockatoo from Australia, recognized by the male’s red head and crested feathers.'},
    211: {'name': 'GILA WOODPECKER', 'description': 'A woodpecker from the southwestern US, known for its black and white markings and ability to nest in cacti.'},
    212: {'name': 'GILDED FLICKER', 'description': 'A woodpecker from North America, known for its golden underwing feathers and desert habitat.'},
    213: {'name': 'GLOSSY IBIS', 'description': 'A wading bird with iridescent green and purple plumage, found in wetlands across the world.'},
    214: {'name': 'GO AWAY BIRD', 'description': 'A noisy African bird named for its loud "go away" call and crest of feathers.'},
    215: {'name': 'GOLD WING WARBLER', 'description': 'A small North American warbler with striking gold and black wing markings.'},
    216: {'name': 'GOLDEN BOWER BIRD', 'description': 'An Australian bird known for its golden plumage and elaborate bower construction for courtship.'},
    217: {'name': 'GOLDEN CHEEKED WARBLER', 'description': 'A rare North American warbler with a bright yellow face and black markings.'},
    218: {'name': 'GOLDEN CHLOROPHONIA', 'description': 'A small South American bird with bright green and yellow plumage, known for its high-pitched calls.'},
    219: {'name': 'GOLDEN EAGLE', 'description': 'A large bird of prey from the Northern Hemisphere, known for its dark brown feathers and golden head.'},
    220: {'name': 'GOLDEN PARAKEET', 'description': 'A bright yellow parrot from Brazil, known for its playful nature and social behavior.'},
    221: {'name': 'GOLDEN PHEASANT', 'description': 'A striking pheasant from China, with a golden crest and bright red body.'},
    222: {'name': 'GOLDEN PIPIT', 'description': 'A small African bird with golden-yellow plumage and a graceful flight pattern.'},
    223: {'name': 'GOULDIAN FINCH', 'description': 'A colorful Australian finch with bright red, green, and yellow plumage.'},
    224: {'name': 'GRANDALA', 'description': 'A deep blue bird from the Himalayas, known for its striking color and high-altitude habitat.'},
    225: {'name': 'GRAY CATBIRD', 'description': 'A North American songbird with gray plumage and a cat-like call.'},
    226: {'name': 'GRAY KINGBIRD', 'description': 'A medium-sized flycatcher from the Americas, known for its gray body and aggressive territorial behavior.'},
    227: {'name': 'GRAY PARTRIDGE', 'description': 'A game bird from Eurasia, known for its mottled gray and brown feathers.'},
    228: {'name': 'GREAT GRAY OWL', 'description': 'A large owl from North America, known for its round face and piercing yellow eyes.'},
    229: {'name': 'GREAT JACAMAR', 'description': 'A tropical bird from South America, with iridescent green and chestnut plumage.'},
    230: {'name': 'GREAT KISKADEE', 'description': 'A large flycatcher from the Americas, known for its bold black and yellow markings and loud calls.'},
    231: {'name': 'GREAT POTOO', 'description': 'A nocturnal bird from Central and South America, known for its cryptic plumage and haunting calls.'},
    232: {'name': 'GREAT TINAMOU', 'description': 'A large, ground-dwelling bird from Central and South America, known for its shy nature and flute-like calls.'},
    233: {'name': 'GREAT XENOPS', 'description': 'A small bird from South America, known for its reddish-brown plumage and ability to cling to tree trunks.'},
    234: {'name': 'GREATER PEWEE', 'description': 'A medium-sized flycatcher from North America, known for its plaintive "peeer" call.'},
    235: {'name': 'GREATOR SAGE GROUSE', 'description': 'A large bird from North America, known for its elaborate mating display involving puffing its chest sacs.'},
    236: {'name': 'GREEN BROADBILL', 'description': 'A small green bird from Southeast Asia, known for its bright green feathers and quiet nature.'},
    237: {'name': 'GREEN JAY', 'description': 'A striking bird from Central and South America, known for its green, blue, and yellow plumage.'},
    238: {'name': 'GREEN MAGPIE', 'description': 'A bright green bird from Southeast Asia, known for its loud calls and striking appearance.'},
    239: {'name': 'GREY CUCKOOSHRIKE', 'description': 'A medium-sized bird from Asia, known for its gray plumage and melodic song.'},
    240: {'name': 'GREY PLOVER', 'description': 'A medium-sized shorebird with gray and white plumage, known for its long-distance migrations.'},
    241: {'name': 'GROVED BILLED ANI', 'description': 'A tropical bird from the Americas, known for its distinctive grooved bill and social behavior.'},
    242: {'name': 'GUINEA TURACO', 'description': 'A green bird from Africa, known for its striking red wing patches and loud calls.'},
    243: {'name': 'GUINEAFOWL', 'description': 'A ground-dwelling African bird with spotted plumage and a loud, cackling call.'},
    244: {'name': 'GURNEYS PITTA', 'description': 'A rare, colorful bird from Southeast Asia, known for its bright blue and orange plumage.'},
    245: {'name': 'GYRFALCON', 'description': 'A large falcon from the Arctic, known for its powerful flight and hunting skills.'},
    246: {'name': 'HAMERKOP', 'description': 'A wading bird from Africa, known for its hammer-shaped head and large, domed nest.'},
    247: {'name': 'HARLEQUIN DUCK', 'description': 'A small, brightly patterned duck from North America, known for its striking plumage.'},
    248: {'name': 'HARLEQUIN QUAIL', 'description': 'A small quail with striking black and white markings.'},
    249: {'name': 'HARPY EAGLE', 'description': 'A powerful bird of prey from South America, known for its large size and striking crown of feathers.'},
    250: {'name': 'HAWAIIAN GOOSE', 'description': 'Also called the Nene, it is the state bird of Hawaii, known for its gentle nature and striped neck.'},
    251: {'name': 'HAWFINCH', 'description': 'A stout finch from Europe and Asia, known for its strong bill used for cracking seeds.'},
    252: {'name': 'HELMET VANGA', 'description': 'A striking blue and black bird from Madagascar, known for its large, hooked bill.'},
    253: {'name': 'HEPATIC TANAGER', 'description': 'A red or reddish-brown songbird from the Americas, known for its sweet, warbling song.'},
    254: {'name': 'HIMALAYAN BLUETAIL', 'description': 'A small blue and orange bird found in the Himalayas, known for its insect-catching ability.'},
    255: {'name': 'HIMALAYAN MONAL', 'description': 'A large pheasant from the Himalayas, known for its iridescent plumage and vibrant colors.'},
    256: {'name': 'HOATZIN', 'description': 'A unique bird from South America, known for its blue face, spiky crest, and ability to digest leaves through fermentation.'},
    257: {'name': 'HOODED MERGANSER', 'description': 'A small diving duck from North America, known for its striking black and white hood.'},
    258: {'name': 'HOOPOES', 'description': 'A colorful bird from Africa, Europe, and Asia, known for its distinctive crown of feathers and "hoo-hoo" call.'},
    259: {'name': 'HORNED GUAN', 'description': 'A rare bird from Central America, known for its red horn-like casque on top of its head.'},
    260: {'name': 'HORNED LARK', 'description': 'A small songbird from North America, recognized by its black "horns" of feathers and melodic song.'},
    261: {'name': 'HORNED SUNGEM', 'description': 'A small South American hummingbird with a striking crest and vibrant plumage.'},
    262: {'name': 'HOUSE FINCH', 'description': 'A small songbird from North America, known for its red head and cheerful warbling song.'},
    263: {'name': 'HOUSE SPARROW', 'description': 'A common small bird found worldwide, known for its adaptability to urban environments.'},
    264: {'name': 'HYACINTH MACAW', 'description': 'The largest flying parrot, native to South America, known for its vibrant blue feathers.'},
    265: {'name': 'IBERIAN MAGPIE', 'description': 'A medium-sized bird from the Iberian Peninsula, known for its blue and black plumage and social behavior.'},
    266: {'name': 'IBISBILL', 'description': 'A wading bird from Central Asia, known for its curved red bill and gray body.'},
    267: {'name': 'IMPERIAL SHAQ', 'description': 'A large, striking bird known for its black and white markings and impressive size.'},
    268: {'name': 'INCA TERN', 'description': 'A seabird from South America, known for its gray body, red beak, and distinctive white mustache.'},
    269: {'name': 'INDIAN BUSTARD', 'description': 'A large ground bird from India, known for its long legs and heavy build.'},
    270: {'name': 'INDIAN PITTA', 'description': 'A brightly colored bird from India, known for its green, blue, and red plumage.'},
    271: {'name': 'INDIAN ROLLER', 'description': 'A colorful bird from South Asia, known for its vibrant blue wings and rolling flight display.'},
    272: {'name': 'INDIAN VULTURE', 'description': 'A large bird of prey from South Asia, known for its bald head and soaring flight.'},
    273: {'name': 'INDIGO BUNTING', 'description': 'A small songbird from North America, known for its brilliant blue plumage.'},
    274: {'name': 'INDIGO FLYCATCHER', 'description': 'A small flycatcher from Southeast Asia, known for its deep blue feathers and quick movements.'},
    275: {'name': 'INLAND DOTTEREL', 'description': 'A small wader from Australia, known for its brown and white plumage and desert habitat.'},
    276: {'name': 'IVORY BILLED ARACARI', 'description': 'A colorful toucan-like bird from South America, known for its large ivory-colored bill.'},
    277: {'name': 'IVORY GULL', 'description': 'A rare Arctic gull, known for its pure white plumage and scavenging behavior.'},
    278: {'name': 'IWI', 'description': 'A Hawaiian honeycreeper with bright red plumage and a curved bill adapted for nectar feeding.'},
    279: {'name': 'JABIRU', 'description': 'A large stork from the Americas, known for its long black bill and white body.'},
    280: {'name': 'JACK SNIPE', 'description': 'A small wader from Eurasia, known for its camouflaged plumage and erratic flight.'},
    281: {'name': 'JANDAYA PARAKEET', 'description': 'A colorful parakeet from Brazil, known for its bright orange, yellow, and green plumage.'},
    282: {'name': 'JAPANESE ROBIN', 'description': 'A small songbird from Japan, known for its bright orange face and sweet song.'},
    283: {'name': 'JAVA SPARROW', 'description': 'A small finch from Indonesia, known for its gray body, black head, and white cheeks.'},
    284: {'name': 'JOCOTOCO ANTPITTA', 'description': 'A large, rare bird from Ecuador, known for its long legs and rich brown plumage.'},
    285: {'name': 'KAGU', 'description': 'A flightless bird from New Caledonia, known for its pale gray plumage and loud calls.'},
    286: {'name': 'KAKAPO', 'description': 'A nocturnal, flightless parrot from New Zealand, known for its green plumage and strong scent.'},
    287: {'name': 'KILLDEAR', 'description': 'A shorebird from North America, known for its loud "kill-deer" call and broken-wing display to distract predators.'},
    288: {'name': 'KING EIDER', 'description': 'A large sea duck from the Arctic, known for its colorful head and large orange bill.'},
    289: {'name': 'KING VULTURE', 'description': 'A large, striking vulture from Central and South America, known for its colorful head and strong build.'},
    290: {'name': 'KIWI', 'description': 'A flightless bird from New Zealand, known for its long bill and nocturnal behavior.'},
    291: {'name': 'KOOKABURRA', 'description': 'A large kingfisher from Australia, known for its distinctive laughing call.'},
    292: {'name': 'LARK BUNTING', 'description': 'A small North American sparrow, known for its black and white breeding plumage.'},
    293: {'name': 'LAZULI BUNTING', 'description': 'A small songbird from North America, known for its bright blue and white plumage.'},
    294: {'name': 'LESSER ADJUTANT', 'description': 'A large stork from South and Southeast Asia, known for its bald head and long bill.'},
    295: {'name': 'LILAC ROLLER', 'description': 'A colorful bird from Africa, known for its lilac chest and acrobatic flight.'},
    296: {'name': 'LITTLE AUK', 'description': 'A small seabird from the Arctic, known for its black and white plumage and fast wingbeats.'},
    297: {'name': 'LOGGERHEAD SHRIKE', 'description': 'A songbird from North America, known for its habit of impaling prey on thorns.'},
    298: {'name': 'LONG-EARED OWL', 'description': 'A medium-sized owl from Eurasia and North America, known for its long ear tufts.'},
    299: {'name': 'MAGPIE GOOSE', 'description': 'A large waterfowl from Australia, known for its black and white plumage and loud calls.'},
    300: {'name': 'MALABAR HORNBILL', 'description': 'A hornbill from India, known for its large yellow bill and striking black and white plumage.'},
    301: {'name': 'MALACHITE KINGFISHER', 'description': 'A small, brightly colored kingfisher with iridescent blue and green plumage, often seen perched near water bodies hunting for fish.'},
    302: {'name': 'MALAGASY WHITE EYE', 'description': 'A small bird native to Madagascar with a distinctive white eye ring, known for its active foraging and melodious calls.'},
    303: {'name': 'MALEO', 'description': 'An endangered bird from Indonesia, known for its large size and unique habit of burying its eggs in volcanic sand for incubation.'},
    304: {'name': 'MALLARD DUCK', 'description': 'A familiar dabbling duck with a glossy green head (male) and mottled brown plumage (female), often seen in ponds and lakes.'},
    305: {'name': 'MANDRIN DUCK', 'description': 'An ornate and colorful duck with striking patterns and iridescent feathers, native to East Asia.'},
    306: {'name': 'MANGROVE CUCKOO', 'description': 'A secretive bird with a long tail and a curved bill, often found in mangrove swamps.'},
    307: {'name': 'MARABOU STORK', 'description': 'A large wading bird with a bald head, massive bill, and a distinctive throat pouch, often scavenging for food.'},
    308: {'name': 'MASKED BOOBY', 'description': 'A large seabird with a black mask and white body, known for its dramatic plunge dives to catch fish.'},
    309: {'name': 'MASKED LAPWING', 'description': 'A ground-nesting bird with a yellow face and spurs on its wings, known for its loud, defensive calls.'},
    310: {'name': 'MCKAYS BUNTING', 'description': 'A rare songbird from Alaska with white and gray plumage, often seen in tundra habitats.'},
    311: {'name': 'MIKADO PHEASANT', 'description': 'An elegant pheasant from Taiwan with deep blue and black plumage and long tail feathers.'},
    312: {'name': 'MOURNING DOVE', 'description': 'A slender, grayish-brown dove with a mournful cooing call, common in North America.'},
    313: {'name': 'MYNA', 'description': 'A highly adaptable bird with brown body, yellow eye patch, and a loud, varied vocal repertoire.'},
    314: {'name': 'NICOBAR PIGEON', 'description': 'A striking pigeon with iridescent green and blue feathers, native to the Nicobar Islands.'},
    315: {'name': 'NOISY FRIARBIRD', 'description': 'A large honeyeater with a bare black head and a loud, cackling call.'},
    316: {'name': 'NORTHERN BEARDLESS TYRANNULET', 'description': 'A small, plain gray flycatcher with a short tail, native to the southwestern United States.'},
    317: {'name': 'NORTHERN CARDINAL', 'description': 'A bright red songbird (male) with a distinctive crest and melodic whistling calls.'},
    318: {'name': 'NORTHERN FLICKER', 'description': 'A woodpecker with spotted plumage and a flash of yellow or red in its wings.'},
    319: {'name': 'NORTHERN FULMAR', 'description': 'A seabird with gray and white plumage, known for its ability to glide over ocean waves.'},
    320: {'name': 'NORTHERN GANNET', 'description': 'A large seabird with white body, black wingtips, and a yellowish head, known for plunge diving.'},
    321: {'name': 'NORTHERN GOSHAWK', 'description': 'A powerful raptor with gray plumage and piercing red eyes, skilled at hunting in dense forests.'},
    322: {'name': 'NORTHERN JACANA', 'description': 'A wading bird with long legs and toes, adapted for walking on floating vegetation.'},
    323: {'name': 'NORTHERN MOCKINGBIRD', 'description': 'A gray songbird known for its ability to mimic the calls of other birds.'},
    324: {'name': 'NORTHERN PARULA', 'description': 'A small warbler with blue and yellow plumage, known for its buzzy song.'},
    325: {'name': 'NORTHERN RED BISHOP', 'description': 'A bright red weaver bird with black markings, native to Africa.'},
    326: {'name': 'NORTHERN SHOVELER', 'description': 'A dabbling duck with a large, spatula-shaped bill used for filtering food from water.'},
    327: {'name': 'OCELLATED TURKEY', 'description': 'A vibrant, iridescent turkey with blue and green plumage, native to Central America.'},
    328: {'name': 'OKINAWA RAIL', 'description': 'A rare and secretive bird with dark plumage, found only in Okinawa, Japan.'},
    329: {'name': 'ORANGE BRESTED BUNTING', 'description': 'A colorful songbird with bright orange chest and blue plumage.'},
    330: {'name': 'ORIENTAL BAY OWL', 'description': 'A small owl with a heart-shaped face and a distinctive, eerie call.'},
    331: {'name': 'OSPREY', 'description': 'A large raptor with white head and dark eye stripe, specialized in catching fish.'},
    332: {'name': 'OSTRICH', 'description': 'The largest living bird, flightless with powerful legs adapted for running.'},
    333: {'name': 'OVENBIRD', 'description': 'A small warbler with an orange crown, known for its loud, ringing song.'},
    334: {'name': 'OYSTER CATCHER', 'description': 'A coastal bird with a long, bright red bill used for prying open shellfish.'},
    335: {'name': 'PAINTED BUNTING', 'description': 'A brightly colored songbird with blue, green, and red plumage.'},
    336: {'name': 'PALILA', 'description': 'A Hawaiian honeycreeper with a yellow head, specialized in eating seeds of the māmane tree.'},
    337: {'name': 'PARADISE TANAGER', 'description': 'A vividly colored bird with green head, blue body, and red rump, native to South America.'},
    338: {'name': 'PARAKETT AKULET', 'description': 'A small parrot with bright green plumage, native to tropical forests.'},
    339: {'name': 'PARUS MAJOR', 'description': 'Also known as the Great Tit, a common songbird with black head, white cheeks, and yellow belly.'},
    340: {'name': 'PATAGONIAN SIERRA FINCH', 'description': 'A South American finch with gray and yellow plumage, adapted to cold climates.'},
    341: {'name': 'PEACOCK', 'description': 'A large and colorful bird known for its iridescent blue-green plumage and extravagant tail feathers.'},
    342: {'name': 'PEREGRINE FALCON', 'description': 'The fastest bird in the world, capable of diving at speeds over 240 mph to catch prey.'},
    343: {'name': 'PHILIPPINE EAGLE', 'description': 'An endangered raptor with a shaggy crest, known as the national bird of the Philippines.'},
    344: {'name': 'PINK ROBIN', 'description': 'A small robin with a soft pink breast and dark plumage, native to Australia.'},
    345: {'name': 'POMARINE JAEGER', 'description': 'A seabird with a hooked bill and long, pointed wings, known for its aggressive hunting tactics.'},
    346: {'name': 'PUFFIN', 'description': 'A seabird with a colorful bill and black-and-white plumage, known for its ability to dive for fish.'},
    347: {'name': 'PURPLE FINCH', 'description': 'A small songbird with reddish-purple plumage, common in North America.'},
    348: {'name': 'PURPLE GALLINULE', 'description': 'A colorful marsh bird with long toes adapted for walking on floating vegetation.'},
    349: {'name': 'PURPLE MARTIN', 'description': 'A large swallow with glossy blue-black plumage, known for its aerial acrobatics.'},
    350: {'name': 'PURPLE SWAMPHEN', 'description': 'A large waterbird with bright purple plumage and long red legs.'},
    351: {'name': 'PYGMY KINGFISHER', 'description': 'A tiny kingfisher with vibrant orange and blue plumage, often found near streams and forest edges.'},
    352: {'name': 'QUETZAL', 'description': 'A striking bird with iridescent green and red plumage, revered in Central American culture.'},
    353: {'name': 'RAINBOW LORIKEET', 'description': 'A brightly colored parrot with a mix of red, blue, green, and yellow plumage, known for its playful behavior.'},
    354: {'name': 'RAZORBILL', 'description': 'A black and white seabird with a thick, sharp bill, known for nesting on rocky cliffs.'},
    355: {'name': 'RED BEARDED BEE EATER', 'description': 'A vibrant green bird with a red throat and beard, known for its skill in catching bees in mid-air.'},
    356: {'name': 'RED BELLIED PITTA', 'description': 'A striking bird with bright red belly and green plumage, native to Southeast Asia.'},
    357: {'name': 'RED BROWED FINCH', 'description': 'A small, social bird with a red brow and olive-green body, often seen in flocks.'},
    358: {'name': 'RED FACED CORMORANT', 'description': 'A seabird with a red face patch and glossy black feathers, known for diving to catch fish.'},
    359: {'name': 'RED FACED WARBLER', 'description': 'A small songbird with a bright red face and gray body, found in high-altitude forests.'},
    360: {'name': 'RED FODY', 'description': 'A small bird from Madagascar with bright red plumage (male) and a sweet, chirping song.'},
    361: {'name': 'RED HEADED DUCK', 'description': 'A diving duck with a reddish head and gray body, common in North America.'},
    362: {'name': 'RED HEADED WOODPECKER', 'description': 'A medium-sized woodpecker with a bright red head and black-and-white wings.'},
    363: {'name': 'RED HONEY CREEPER', 'description': 'A small nectar-feeding bird with striking red plumage and a long, curved bill.'},
    364: {'name': 'RED NAPED TROGON', 'description': 'A colorful bird with a red belly, black head, and green back, found in Asian forests.'},
    365: {'name': 'RED TAILED HAWK', 'description': 'A large raptor with a reddish tail, known for soaring and hunting small mammals.'},
    366: {'name': 'RED TAILED THRUSH', 'description': 'A songbird with a reddish tail and soft brown plumage, known for its melodious call.'},
    367: {'name': 'RED WINGED BLACKBIRD', 'description': 'A blackbird with red and yellow shoulder patches, known for its distinctive call.'},
    368: {'name': 'RED WISKERED BULBUL', 'description': 'A medium-sized songbird with a red patch under its eye and a tall crest.'},
    369: {'name': 'REGENT BOWERBIRD', 'description': 'A stunning bird with glossy black plumage and bright yellow markings, known for building elaborate courtship displays.'},
    370: {'name': 'RING-NECKED PHEASANT', 'description': 'A large game bird with a green head, red face, and a long, pointed tail.'},
    371: {'name': 'ROADRUNNER', 'description': 'A fast-running bird with a long tail and crest, known for hunting lizards and insects.'},
    372: {'name': 'ROBIN', 'description': 'A small, familiar songbird with a red breast and sweet, warbling song.'},
    373: {'name': 'ROCK DOVE', 'description': 'Also known as the common pigeon, with gray plumage and iridescent neck feathers.'},
    374: {'name': 'ROSY FACED LOVEBIRD', 'description': 'A small, social parrot with rosy facial markings and green body feathers.'},
    375: {'name': 'ROUGH LEG BUZZARD', 'description': 'A large raptor with feathered legs and a broad wingspan, known for soaring over open fields.'},
    376: {'name': 'ROYAL FLYCATCHER', 'description': 'A colorful bird with a dramatic red and blue crest that it fans out during courtship.'},
    377: {'name': 'RUBY THROATED HUMMINGBIRD', 'description': 'A small hummingbird with iridescent green plumage and a bright red throat patch (male).'},
    378: {'name': 'RUDY KINGFISHER', 'description': 'A medium-sized kingfisher with rufous plumage, known for its sharp hunting skills.'},
    379: {'name': 'RUFOUS KINGFISHER', 'description': 'A bright orange kingfisher with a long bill, often found near forest streams.'},
    380: {'name': 'RUFUOS MOTMOT', 'description': 'A tropical bird with bright rufous plumage and a long tail tipped with racket-shaped feathers.'},
    381: {'name': 'SAMATRAN THRUSH', 'description': 'A rare songbird with grayish plumage, native to the forests of Sumatra.'},
    382: {'name': 'SAND MARTIN', 'description': 'A small swallow with brown and white plumage, known for nesting in riverbanks.'},
    383: {'name': 'SANDHILL CRANE', 'description': 'A tall, gray crane with a red crown, known for its graceful mating dances.'},
    384: {'name': 'SATYR TRAGOPAN', 'description': 'A brilliantly colored pheasant with red and blue plumage, native to the Himalayas.'},
    385: {'name': 'SCARLET CROWNED FRUIT DOVE', 'description': 'A small, colorful dove with a red crown and green body.'},
    386: {'name': 'SCARLET IBIS', 'description': 'A bright red wading bird with long legs and a downward-curved bill.'},
    387: {'name': 'SCARLET MACAW', 'description': 'A large parrot with red, blue, and yellow feathers, known for its loud calls and playful nature.'},
    388: {'name': 'SCARLET TANAGER', 'description': 'A striking songbird with bright red plumage (male) and a sweet, warbling song.'},
    389: {'name': 'SHOEBILL', 'description': 'A large, prehistoric-looking bird with a massive, shoe-shaped bill, native to African swamps.'},
    390: {'name': 'SHORT BILLED DOWITCHER', 'description': 'A shorebird with a short bill and brown plumage, often seen foraging in mudflats.'},
    391: {'name': 'SKUA', 'description': 'A large seabird known for its aggressive behavior and ability to steal food from other birds.'},
    392: {'name': 'SMITHS LONGSPUR', 'description': 'A small songbird with streaked brown and buff plumage, known for its melodious flight song.'},
    393: {'name': 'SNOWY EGRET', 'description': 'A small white heron with black legs and yellow feet, known for its graceful hunting style.'},
    394: {'name': 'SNOWY OWL', 'description': 'A large white owl with yellow eyes, native to Arctic tundra.'},
    395: {'name': 'SNOWY PLOVER', 'description': 'A small shorebird with sandy-colored plumage, often found on beaches and mudflats.'},
    396: {'name': 'SORA', 'description': 'A small rail with brown and gray plumage, known for its secretive nature in marshes.'},
    397: {'name': 'SPANGLED COTINGA', 'description': 'A bright blue bird with spangled plumage, native to South American rainforests.'},
    398: {'name': 'SPLENDID WREN', 'description': 'A small, iridescent blue bird known for its lively song and active behavior.'},
    399: {'name': 'SPOON BILED SANDPIPER', 'description': 'A critically endangered shorebird with a unique spoon-shaped bill.'},
    400: {'name': 'SPOONBILL', 'description': 'A wading bird with a long, flat, spoon-shaped bill, known for sweeping its bill side to side to catch small aquatic creatures.'},
    401: {'name': 'SPOTTED CATBIRD', 'description': 'A rainforest bird from Australia, named for its cat-like call and spotted green plumage.'},
    402: {'name': 'SRI LANKA BLUE MAGPIE', 'description': 'A striking blue bird native to Sri Lanka, known for its long tail, raucous calls, and social behavior.'},
    403: {'name': 'STEAMER DUCK', 'description': 'A large, flightless duck from South America, known for "steaming" across water using its wings.'},
    404: {'name': 'STORK BILLED KINGFISHER', 'description': 'A large kingfisher with a massive red bill, native to South Asia, known for its loud calls and impressive fishing skills.'},
    405: {'name': 'STRAWBERRY FINCH', 'description': 'A small, vibrant red bird from South Asia, named for its strawberry-like speckled plumage.'},
    406: {'name': 'STRIPED OWL', 'description': 'A medium-sized owl from Central and South America, characterized by its striped plumage and distinctive facial markings.'},
    407: {'name': 'STRIPPED MANAKIN', 'description': 'A small bird from South America, known for its bright plumage and elaborate courtship dances.'},
    408: {'name': 'STRIPPED SWALLOW', 'description': 'A slender swallow with striped underparts, found in Africa, known for its graceful flight.'},
    409: {'name': 'SUPERB STARLING', 'description': 'A brightly colored starling from East Africa, known for its iridescent blue and orange feathers and social nature.'},
    410: {'name': 'SWINHOES PHEASANT', 'description': 'A striking pheasant from Taiwan, known for its deep blue plumage and red facial markings.'},
    411: {'name': 'TAILORBIRD', 'description': 'A small songbird from Asia, known for stitching leaves together to create its nest using plant fibers.'},
    412: {'name': 'TAIWAN MAGPIE', 'description': 'An intelligent and striking blue-and-black bird from Taiwan, known for its loud calls and social behavior.'},
    413: {'name': 'TAKAHE', 'description': 'A large, flightless bird from New Zealand, known for its deep blue and green plumage and strong red beak.'},
    414: {'name': 'TASMANIAN HEN', 'description': 'A ground-dwelling bird from Tasmania, known for its fast running and territorial behavior.'},
    415: {'name': 'TEAL DUCK', 'description': 'A small, colorful dabbling duck, known for its bright green and brown plumage and swift flight.'},
    416: {'name': 'TIT MOUSE', 'description': 'A small, agile bird from North America, known for its lively personality and tufted head.'},
    417: {'name': 'TOUCHAN', 'description': 'Likely referring to "Toucan," a tropical bird known for its large, colorful beak and vibrant plumage.'},
    418: {'name': 'TOWNSENDS WARBLER', 'description': 'A small songbird from North America, with bright yellow and black markings and a melodic song.'},
    419: {'name': 'TREE SWALLOW', 'description': 'A sleek swallow with iridescent blue feathers, known for its agile flight and insect-catching skills.'},
    420: {'name': 'TRICOLORED BLACKBIRD', 'description': 'A social bird from North America, known for its glossy black feathers and distinctive red and white shoulder patches.'},
    421: {'name': 'TROPICAL KINGBIRD', 'description': 'A large flycatcher from the Americas, known for its bright yellow belly and aggressive defense of its territory.'},
    422: {'name': 'TRUMPETER SWAN', 'description': 'A large North American swan, known for its pure white feathers and deep, trumpet-like call.'},
    423: {'name': 'TURKEY VULTURE', 'description': 'A large scavenger bird from the Americas, recognized by its bald red head and keen sense of smell.'},
    424: {'name': 'TURQUOISE MOTMOT', 'description': 'A colorful bird from Central America, known for its turquoise-blue feathers and racket-shaped tail.'},
    425: {'name': 'UMBRELLA BIRD', 'description': 'A large bird from South America with a distinctive umbrella-like crest and loud, booming call.'},
    426: {'name': 'VARIED THRUSH', 'description': 'A North American songbird with striking orange and black markings, known for its haunting, flute-like song.'},
    427: {'name': 'VEERY', 'description': 'A small North American thrush with warm brown plumage and a soft, downward-spiraling song.'},
    428: {'name': 'VENEZUELIAN TROUPIAL', 'description': 'A bright orange and black bird from Venezuela, known for its striking coloration and melodic song.'},
    429: {'name': 'VERMILION FLYCATHER', 'description': 'A small, brilliant red flycatcher from the Americas, known for its acrobatic insect-catching skills.'},
    430: {'name': 'VICTORIA CROWNED PIGEON', 'description': 'A large blue pigeon from New Guinea, known for its elegant crest and deep cooing call.'},
    431: {'name': 'VIOLET GREEN SWALLOW', 'description': 'A slender North American swallow with iridescent green and violet plumage, known for its swift flight.'},
    432: {'name': 'VIOLET TURACO', 'description': 'A striking African bird with deep violet feathers and a bright red bill, known for its loud, cackling call.'},
    433: {'name': 'VULTURINE GUINEAFOWL', 'description': 'A large African bird with striking blue and black plumage, known for its vulture-like head.'},
    434: {'name': 'WALL CREAPER', 'description': 'A small bird from Europe and Asia, known for its gray plumage and bright red wing patches, often seen scaling cliffs.'},
    435: {'name': 'WATTLED CURASSOW', 'description': 'A large South American bird with black plumage and distinctive red or yellow wattles on its face.'},
    436: {'name': 'WATTLED LAPWING', 'description': 'A medium-sized wading bird from Africa, recognized by its yellow wattles and sharp calls.'},
    437: {'name': 'WHIMBREL', 'description': 'A large shorebird with a long, curved bill, known for its migratory habits and haunting calls.'},
    438: {'name': 'WHITE BROWED CRAKE', 'description': 'A small wetland bird from Southeast Asia, recognized by its white eyebrow stripe and shy nature.'},
    439: {'name': 'WHITE CHEEKED TURACO', 'description': 'A colorful African bird with green plumage and white facial markings, known for its loud, resonant call.'},
    440: {'name': 'WHITE CRESTED HORNBILL', 'description': 'A large African hornbill with a striking white crest and a massive bill, known for its loud, cackling calls.'},
    441: {'name': 'WHITE NECKED RAVEN', 'description': 'A large African raven with glossy black feathers and a distinctive white patch on its neck.'},
    442: {'name': 'WHITE TAILED TROPIC', 'description': 'A seabird with long, white tail feathers, known for its graceful flight and tropical habitat.'},
    443: {'name': 'WHITE THROATED BEE EATER', 'description': 'A slender African bird with green plumage and a white throat, known for catching insects in mid-air.'},
    444: {'name': 'WILD TURKEY', 'description': 'A large North American bird with iridescent feathers and a fan-like tail, known for its gobbling call.'},
    445: {'name': 'WILSONS BIRD OF PARADISE', 'description': 'A brilliantly colored bird from Indonesia, known for its striking blue and red plumage and elaborate courtship display.'},
    446: {'name': 'WOOD DUCK', 'description': 'A North American duck with iridescent plumage and striking markings, known for nesting in tree cavities.'},
    447: {'name': 'YELLOW BELLIED FLOWERPECKER', 'description': 'A small bird from Southeast Asia, known for its yellow belly and diet of fruit and nectar.'},
    448: {'name': 'YELLOW CACIQUE', 'description': 'A tropical bird from Central and South America, known for its bright yellow and black plumage and complex song.'},
    449: {'name': 'YELLOW HEADED BLACKBIRD', 'description': 'A North American bird with striking yellow and black plumage, known for its loud, harsh calls.'}

}




def ClassifyBird(request):
    from django.http import HttpResponseServerError

    if request.method == 'POST':
        import torchvision.transforms as transforms
        image_file = request.FILES['image']

        # Use FileSystemStorage to save the uploaded image
        fs = FileSystemStorage(location="media/output/")
        filename = fs.save(image_file.name, image_file)
        image_path = os.path.join(settings.MEDIA_ROOT, 'output', filename)
        im = Image.open(image_path)

        stats = ((0.4758, 0.4685, 0.3870), (0.2376, 0.2282, 0.2475))
        transform = transforms.Compose([transforms.Resize((250, 250)), transforms.ToTensor(), transforms.Normalize(*stats, inplace=True)])
        img = transform(im)
        device = get_default_device()
        # Convert to a batch of 1
        xb = to_device(img.unsqueeze(0), device)

        model_path = os.path.join(settings.MEDIA_ROOT, 'trained-models', 'bird-resnet34best.pth')

        # Get predictions from model
        model = to_device(ResNet34(3, 450), device)

        class BirdResnet(nn.Module):
            def __init__(self):
                super().__init__()
                # Using the pretrained model
                self.network = model

            def forward(self, xb):
                return self.network(xb)

        model = BirdResnet()
        model.load_state_dict(torch.load(model_path, map_location=torch.device(device)))
        model.eval()
        with torch.no_grad():
            yb = model(xb)

        # Pick index with highest probability
        prob = nn.Softmax(dim=1)
        yb = prob(yb)
        _, preds = torch.max(yb, dim=1)

        # Retrieve the class label and description
        bird_data = bird_name_map.get(preds[0].item(), {'name': 'Unknown Bird', 'description': 'No description available'})
        bird_name = bird_data['name']
        bird_description = bird_data['description']

        probability = str(round(torch.max(yb).item(), 4) * 100) + '%'

        # Save the image generated by Matplotlib to a file
        output_image_path = os.path.join(settings.MEDIA_ROOT, 'output', 'output_image.png')

        try:
            plt.imshow(im)
            plt.savefig(output_image_path)
            plt.close()
        except Exception as e:
            return HttpResponseServerError(f"Error displaying image: {str(e)}")

        data = {
            'bird_name': bird_name,
            'bird_description': bird_description,
            'probability': probability,
        }

        # Pass the output image path to the template
        return render(request, 'users/classify.html', data)

    else:
        return render(request, 'users/classify.html', {})

# views.py

# views.py
from django.shortcuts import render
from django.http import JsonResponse
import os
import pathlib
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.models import Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense
from django.conf import settings

def train_model(request):
    if request.method == 'POST':
        # Define the paths to your training, test, and validation data
        train = os.path.join(settings.MEDIA_ROOT, 'train')
        test = os.path.join(settings.MEDIA_ROOT, 'test')
        valid = os.path.join(settings.MEDIA_ROOT, 'valid')

        # Function to process data
        def process(data):
            path = pathlib.Path(data)
            filepaths = list(path.glob(r"*/*.jpg"))
            labels = list(map(lambda x: os.path.split(os.path.split(x)[0])[1], filepaths))
            df1 = pd.Series(filepaths, name='filepaths').astype(str)
            df2 = pd.Series(labels, name='labels')
            df = pd.concat([df1, df2], axis=1)
            return df

        # Process the data
        df_train = process(train)
        df_test = process(test)
        df_valid = process(valid)

        df_train = df_train.sample(frac=1).reset_index(drop=True)

        # Create and compile your model
        pretrained_model = ResNet50(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet',
            pooling='avg'
        )
        pretrained_model.trainable = False

        x = Dense(120, activation='relu')(pretrained_model.output)
        x = Dense(120, activation='relu')(x)
        outputs = Dense(10, activation='softmax')(x)
        model = Model(inputs=pretrained_model.input, outputs=outputs)
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # Train your model
        train_generator = ImageDataGenerator(preprocessing_function=preprocess_input)
        valid_generator = ImageDataGenerator(preprocessing_function=preprocess_input)

        train_image = train_generator.flow_from_dataframe(dataframe=df_train,
                                                          x_col='filepaths',
                                                          y_col='labels',
                                                          target_size=(224, 224),
                                                          batch_size=16,
                                                          subset='training',
                                                          random_seed=42)

        valid_image = valid_generator.flow_from_dataframe(dataframe=df_valid,
                                                          x_col='filepaths',
                                                          y_col='labels',
                                                          subset='training',
                                                          target_size=(224, 224),
                                                          batch_size=32)

        mo_fit = model.fit(train_image, validation_data=valid_image, epochs=5)

        # Plot and display training progress
        history_df = pd.DataFrame(mo_fit.history)

        # Plot accuracy
        plt.figure(figsize=(8, 6))
        plt.plot(history_df['accuracy'], label='Training Accuracy')
        plt.plot(history_df['val_accuracy'], label='Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.title('Training Accuracy vs. Validation Accuracy')
        accuracy_plot_path = 'static/accuracy_plot.png'
        plt.savefig(accuracy_plot_path)

        # Plot loss
        plt.figure(figsize=(8, 6))
        plt.plot(history_df['loss'], label='Training Loss')
        plt.plot(history_df['val_loss'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training Loss vs. Validation Loss')
        loss_plot_path = 'static/loss_plot.png'
        plt.savefig(loss_plot_path)

        # Return the paths to the saved plots along with the rendered template
        context = {
            'accuracy_plot': accuracy_plot_path,
            'loss_plot': loss_plot_path,
        }
        
        return render(request, 'users/train_model.html', context)
    else:
        return render(request, 'users/train_model.html')
