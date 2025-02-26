%%%%%%%%%%%%%% 2R Robotic Arm Forward Kinematics%%%%%%%%%

% Longitudes de los eslabones
L1 = 16.5; 
L2 = 5;
L3 = 9;

% Parámetros DH en el orden: theta, d, a, alpha
DH = [0 L1 0 0;
      pi/2 0 0 -pi/2
      0 L2 L3 0];

% Crear los eslabones del robot
C(1) = Link('revolute', 'd', DH(1,2), 'a', DH(1,3), 'alpha', DH(1,4));
C(2) = Link('revolute', 'd', DH(2,2), 'a', DH(2,3), 'alpha', DH(2,4));
C(3) = Link('revolute', 'd', DH(3,2), 'a', DH(3,3), 'alpha', DH(3,4));
% Crear el objeto del robot
RR = SerialLink(C, 'name', '2R Robotic Arm');

% Ángulos iniciales de las articulaciones
qi = [0 0 0];

% Ángulos deseados de las articulaciones
qd = [pi 0 pi];


qt = jtraj(qi,qd,100);
% Encontrar la pose cartesiana inicial usando FK
Ti = RR.fkine(qi);

% Encontrar la pose cartesiana deseada usando FK
Td = RR.fkine(qd);

% Mostrar la pose deseada
disp('Pose deseada Td:');
disp(Td);

% Graficar las posiciones
plot(RR,qt)
