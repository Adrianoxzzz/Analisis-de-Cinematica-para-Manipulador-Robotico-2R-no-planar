z = 19.23 ; x = 3.893; y = 9.132;

s2 = -(z-16.5)/9;
c2 = sqrt(1-s2^2);
k2 = atan2(s2,c2)

% s1 =((5/c2) * x + 9 * y)/(-25/c2 + 81 * c2)
c1 = -(25-81*c2^2)/(9*c2*x+5*y)
s1 = sqrt(1-c1^2)
k1  = atan2(s1,c1)


 k3 = 0;
 l1 = 16.5;
 l2 = 5;
 l3 = 9;
% syms k1 k2 l1 l2 l3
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

