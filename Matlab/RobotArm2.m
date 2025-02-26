%%%%%%%%%%%%%%%% 2R Robotic Arm Foward Kinematics%%%%%%%%%

%Take L1 = 2 and L2 = 5 for this example

L1 = 16.5, L2 = 9

%Write the DH parameters in this order: theta,d,a,alpha

DH= [0 0 L1 0 ;0 5 0 1.5708;]

%Creating the robot links

L(1) = Link('revolute',DH(1,1:4),'modified')
L(2) = Link('revolute',DH(2,1:4),'modified')
%Creating the robot object

RRR = SerialLink(L,'name','3R example Robot')


%Initial Joint Angles

qi = [0 0 ]

%Desired joint angles:

qd = [pi/4 pi/4]

%To find the initial Cartesian pose using FK

Ti = fkine(RRR,qi)

%To find the initial Cartesian pose using FK

Td = fkine(RRR,qd)

%To plot each one of these position

figure(1);
plot(RRR,qd),view(2) %Set Plot en 2D


