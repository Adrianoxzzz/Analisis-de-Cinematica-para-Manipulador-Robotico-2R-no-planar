% k1 = 3.14;
%  k2 = 3.14; %para este sistema quien decide la inclinaciones k2
  k3 = 0;
%  l1 = 16.5;
%  l2 = 5;
%  l3 = 9;
syms k1 k2 l1 l2 l3
T01 = [cos(k1) -sin(k1) 0 0;
    sin(k1) cos(k1) 0 0 ; 
    0 0 1 l1;
    0 0 0 1];
T12 = [cos(k2) -sin(k2) 0 0;
    0 0 1 0; 
    -sin(k2) -cos(k2) 0 0;
    0 0 0 1];
T23 = [cos(k3) -sin(k3) 0 l3;
    sin(k3) cos(k3) 0 0 ; 
    0 0 1 l2;
    0 0 0 1];

T13 = T12*T23;
T03b = T01*T13;
T_origin = eye(4);
T_result = T_origin*T03b;
sTR = T_result

% Mostrar la matriz resultante numérica
disp('Matriz de transformación resultante:');
disp(sTR);

% % Extraer la posición del gripper
% posicion = T_result(1:3, 4);
% disp('Posición del gripper:');
% disp(['X: ', num2str(posicion(1))]);
% disp(['Y: ', num2str(posicion(2))]);
% disp(['Z: ', num2str(posicion(3))]);
% 
% % Extraer la orientación del gripper (rotación 3x3)
% orientacion = T_result(1:3, 1:3);
% disp('Orientación del gripper (matriz de rotación):');
% disp(orientacion);

