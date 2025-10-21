import os
import xml.etree.ElementTree as ET

classes=['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']
class_mp={name:idx for idx,name in enumerate(classes)}

# YOLO Format: <class_id> <x_center> <y_center> <box_width> <box_height>
# Each value is normalized between 0 and 1 relative to the 'image dimensions'

def xml_to_yolo(xml_folder,op_folder):
    os.makedirs(op_folder,exist_ok=True)
    for xmlfile in os.listdir(xml_folder):
        xmlpath=os.path.join(xml_folder,xmlfile)
        tree=ET.parse(xmlpath)
        root=tree.getroot()

        img_width=int(root.find('size/width').text) # These are elements so to get the text use .text, then convert to integer using int()
        img_height=int(root.find('size/height').text)

        yolo=[]

        for obj in root.findall('object'):
            class_name=obj.find('name').text
            class_id=class_mp[class_name]

            bndbox=obj.find('bndbox')
            xmin=int(bndbox.find('xmin').text) # These are elements not integers so get the content first using .text, then convert to integer using int()
            xmax=int(bndbox.find('xmax').text)
            ymin=int(bndbox.find('ymin').text)
            ymax=int(bndbox.find('ymax').text)

            x_center=((xmin+xmax)/2)/img_width
            y_center=((ymin+ymax)/2)/img_height
            box_width=(xmax-xmin)/img_width
            box_height=(ymax-ymin)/img_height

            yolo.append(f"{class_id} {x_center} {y_center} {box_width} {box_height}")
        
        txtfilename=os.path.splitext(xmlfile)[0]+".txt"
        txt_path=os.path.join(op_folder,txtfilename)

        with open(txt_path,'w') as f:
            f.write("\n".join(yolo)) #yolo: list of strings -> single string separated by  new line 
        print(f"Converted {xmlfile} -> {txtfilename}")

xml_to_yolo("data/train/annotations","data/train/labels")
xml_to_yolo("data/validation/annotations","data/validation/labels")

# Run python scripts/xml_to_yolo.py in terminal
